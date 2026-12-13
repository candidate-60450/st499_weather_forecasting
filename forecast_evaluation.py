"""Verify weather forecasts separately by lead, variable, and spatial aggregation."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from weather_model import BacktestResult, Prediction, WeatherPanel


_POINT_METRICS = {"rmse", "mae"}
_JOINT_METRICS = {"energy_score", "variogram_score"}
_METRICS = _POINT_METRICS | _JOINT_METRICS | {"crps"}
_MODES = ("by_location", "across_locations")
_COLUMNS = ["metric", "lead", "variable", "location", "score", "n_origins"]


def _metric_modes(metrics, n_locations):
    if not isinstance(metrics, Mapping) or not metrics:
        raise ValueError("Supply a mapping from metric names to location aggregation modes")
    requested = {}
    for metric, modes in metrics.items():
        if metric not in _METRICS:
            raise ValueError(f"Unknown forecast metric: {metric!r}")
        if isinstance(modes, str):
            modes = (modes,)
        if not isinstance(modes, (tuple, list)) or not modes or any(mode not in _MODES for mode in modes):
            raise ValueError(f"{metric} requires by_location, across_locations, or both")
        requested[metric] = tuple(dict.fromkeys(modes))
        if metric in _JOINT_METRICS and (requested[metric] != ("across_locations",) or n_locations < 2):
            raise ValueError(f"{metric} requires across_locations and at least two locations")
    return requested


def _forecast_batches(result, observations):
    schema = result.schema
    if isinstance(result, Prediction):
        axes = pd.MultiIndex.from_product(
            (result.dates, schema.locations, schema.variables), names=("date", "location", "variable")
        )
        observed = observations.observations(result.dates, schema, allow_missing=True)
        mean = result.summary["mean"].reindex(axes).to_numpy().reshape(observed.shape)
        yield result.leads, mean, observed, result.paths
        return

    for origin, rows in result.predictions.groupby("origin", sort=False):
        leads = np.sort(rows["lead"].unique())
        axes = pd.MultiIndex.from_product(
            (leads, schema.locations, schema.variables), names=("lead", "location", "variable")
        )
        aligned = rows.set_index(axes.names)[["mean", "observed"]].reindex(axes)
        shape = (len(leads), *schema.shape)
        paths = result.paths[origin] if result.paths is not None else None
        yield leads, aligned["mean"].to_numpy().reshape(shape), aligned["observed"].to_numpy().reshape(shape), paths


def _crps(paths, observed):
    # Sorting gives the exact empirical pairwise term without constructing all draw pairs.
    errors = paths - observed
    n = len(paths)
    weights = (2 * np.arange(n) + 1 - n) / n**2
    pair_term = np.einsum("m,mlv->lv", weights, np.sort(errors, axis=0))
    return np.abs(errors).mean(axis=0) - pair_term


def _energy_score(paths, observed, beta):
    # Pic et al. (2025), Eq. 12, applied to the empirical ensemble.
    distance_to_observed = np.linalg.norm(paths - observed, axis=1)
    first_term = np.mean(distance_to_observed**beta, axis=0)
    pair_term = np.empty(observed.shape[1])
    for variable in range(observed.shape[1]):
        distances = pdist(paths[:, :, variable])
        np.power(distances, beta, out=distances)
        pair_term[variable] = distances.sum() / len(paths)**2
    return first_term - pair_term


def _variogram_score(paths, observed, gamma):
    # Scheuerer and Hamill (2015)
    left, right = np.triu_indices(observed.shape[0], k=1)
    observed_differences = np.abs(observed[left] - observed[right])**gamma
    forecast_differences = np.abs(paths[:, left] - paths[:, right])**gamma
    squared_errors = (observed_differences - forecast_differences.mean(axis=0))**2
    # Unit weights, with each unordered pair counted twice as in the published sum.
    return 2 * squared_errors.sum(axis=0)


def _losses(metrics, mean, observed, paths, beta, gamma):
    if _POINT_METRICS.intersection(metrics):
        if not np.isfinite(mean).all():
            raise ValueError("Forecast means must be finite")
        absolute_error = np.abs(mean - observed)
    for metric in metrics:
        if metric == "rmse":
            yield metric, absolute_error**2
        elif metric == "mae":
            yield metric, absolute_error
        elif metric == "crps":
            yield metric, _crps(paths, observed)
        elif metric == "energy_score":
            yield metric, _energy_score(paths, observed, beta)
        else:
            yield metric, _variogram_score(paths, observed, gamma)


def evaluate_forecasts(result, *, metrics, observations=None, beta=1.0, gamma=0.5):
    """Return one score per requested metric, lead, variable, and applicable location.

    Pass a Prediction and its verifying WeatherPanel, or a BacktestResult with
    observations already attached. Map each metric name to "by_location",
    "across_locations", or a tuple of both. Energy and variogram scores require
    across_locations and at least two locations. Probabilistic metrics require
    forecasts generated with return_paths=True.

    Scores average over verified origins. Across locations, marginal losses
    also average over locations, and RMSE takes the square root after pooling
    squared errors. Joint scores use the location vector for each variable.
    CRPS and energy score evaluate the empirical ensemble, and the variogram
    score uses unit pair weights.

    Across-location rows have a missing location label. The n_origins column
    counts verified origins, and a lead with no observations has a NaN score.
    """
    if isinstance(result, Prediction):
        if not isinstance(observations, WeatherPanel):
            raise TypeError("Pass observations as a WeatherPanel for a Prediction")
    elif isinstance(result, BacktestResult):
        if observations is not None:
            raise ValueError("A BacktestResult already has attached observations")
    else:
        raise TypeError("Pass a weather_model Prediction or BacktestResult")

    schema = result.schema
    requested = _metric_modes(metrics, len(schema.locations))
    if "energy_score" in requested and (not isinstance(beta, Real) or not 0 < beta < 2):
        raise ValueError("Energy score beta must be in (0, 2)")
    if "variogram_score" in requested and (not isinstance(gamma, Real) or not 0 < gamma <= 2):
        raise ValueError("Variogram score gamma must be in (0, 2]")
    needs_paths = bool(requested.keys() - _POINT_METRICS)
    if needs_paths and result.paths is None:
        raise ValueError("Probabilistic metrics require return_paths=True")

    counts = Counter()
    totals = defaultdict(float)
    for leads, means, observations_by_lead, paths in _forecast_batches(result, observations):
        for index, lead in enumerate(leads):
            counts.setdefault(lead, 0)
            observed = observations_by_lead[index]
            if np.isnan(observed).all():
                continue
            if not np.isfinite(observed).all():
                raise ValueError("Observed forecast targets must be finite")
            draws = paths[:, index] if needs_paths else None
            if needs_paths and (not len(draws) or not np.isfinite(draws).all()):
                raise ValueError("Probabilistic metrics require a nonempty ensemble of finite draws")

            counts[lead] += 1
            for metric, loss in _losses(requested, means[index], observed, draws, beta, gamma):
                for mode in requested[metric]:
                    if mode == "across_locations" and metric not in _JOINT_METRICS:
                        totals[metric, mode, lead] += loss.mean(axis=0)
                    else:
                        totals[metric, mode, lead] += loss

    rows = []
    for metric, modes in requested.items():
        for mode in modes:
            locations = schema.locations if mode == "by_location" else (None,)
            for lead, count in sorted(counts.items()):
                if count:
                    scores = totals[metric, mode, lead].reshape(len(locations), -1) / count
                    if metric == "rmse":
                        scores = np.sqrt(scores)
                else:
                    scores = np.full((len(locations), len(schema.variables)), np.nan)
                for variable_index, variable in enumerate(schema.variables):
                    for location_index, location in enumerate(locations):
                        rows.append((metric, lead, variable, location, scores[location_index, variable_index], count))
    return pd.DataFrame(rows, columns=_COLUMNS)
