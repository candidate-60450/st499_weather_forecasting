"""Score a saved main model experiment against IFS and generate its LaTeX results."""

import json

import numpy as np
import pandas as pd
import xarray as xr

from forecast_evaluation import _crps, _energy_score, _variogram_score
from weather_model import WeatherModel
from weather_model.prediction import _floor_output

from . import IFS_DATASET


SOLAR = "downward_short_wave_radiation_flux_surface"
FIELDS = {
    "temperature_2m": ("degree_Celsius", "instant"),
    SOLAR: ("W m-2", "avg"),
    "wind_u_100m": ("m s-1", "instant"),
    "wind_v_100m": ("m s-1", "instant"),
}
MEANS = {"ar": "AR", "var": "VAR", "mar": "MAR", "joint_var": "Joint VAR"}
SCALES = {"independent": "Independent", "dcc": "DCC", "matrix": "Matrix GARCH"}
VARIANTS = [f"{mean}__{scale}" for mean in MEANS for scale in SCALES]
METRICS = ("energy_score", "variogram_score")
LEADS = np.arange(1, 6)
PERTURBED_MEMBERS = 50
STEP_HOURS = 3
FOCUS_MEAN = "joint_var"
FOCUS = f"{FOCUS_MEAN}__matrix"
ENDPOINTS = np.array([0, len(LEADS) - 1])
POINT_METRICS = ("mae", "rmse")
MARGINAL_METRICS = ("crps", *POINT_METRICS)
ROLES = ("Good", "Typical", "Bad")
PIT_BINS = np.linspace(0, 1, 11)
PIT_SEED = 42
MODEL_MEMBERS = 100


def daily_ensemble(dataset, panel):
    """Return initialization × member × UTC day × city × variable."""
    steps = np.arange(0, 24 * len(LEADS) + 1, STEP_HOURS)
    if not np.array_equal(dataset.lead_time.values, steps * np.timedelta64(1, "h")):
        raise ValueError("Expected three-hourly IFS lead times from 0 to 120 hours")
    times = dataset.init_time.values
    if (
        not np.array_equal(times, times.astype("datetime64[D]"))
        or not np.array_equal(dataset.valid_time.values, times[:, None] + dataset.lead_time.values)
    ):
        raise ValueError("Expected 00 UTC initializations and consistent IFS valid times")
    if not np.array_equal(dataset.ensemble_member.values, np.arange(PERTURBED_MEMBERS + 1)):
        raise ValueError("Expected the IFS control member and 50 perturbed members")
    dataset = dataset.sel(location=panel["locations"])
    for axis in ("latitude", "longitude"):
        expected = [panel["location_metadata"][city][axis] for city in panel["locations"]]
        actual = dataset[axis].values
        if axis == "longitude":
            actual, expected = actual % 360, np.asarray(expected) % 360
        if not np.allclose(actual, expected, rtol=0, atol=1e-8):
            raise ValueError(f"IFS and ERA5 {axis} coordinates differ")

    fields = {}
    for name, (unit, step_type) in FIELDS.items():
        field = dataset[name]
        if (field.attrs.get("units"), field.attrs.get("step_type")) != (unit, step_type):
            raise ValueError(f"Unexpected IFS units or step type for {name}")
        fields[name] = field.transpose("init_time", "lead_time", "ensemble_member", "location").values

    shape = (len(times), len(LEADS), 24 // STEP_HOURS, PERTURBED_MEMBERS + 1, len(dataset.location))
    daily = {
        "t2m": fields["temperature_2m"][:, :-1].reshape(shape).mean(axis=2, dtype=np.float64),
        "ws100": np.hypot(fields["wind_u_100m"][:, :-1], fields["wind_v_100m"][:, :-1],
                          dtype=np.float64).reshape(shape).mean(axis=2),
        # Fluxes describe the preceding interval, including the one ending at the next midnight.
        "ssrd": fields[SOLAR][:, 1:].reshape(shape).sum(axis=2, dtype=np.float64) * STEP_HOURS,
    }
    return np.stack([daily[name] for name in panel["variables"]], axis=-1).swapaxes(1, 2)


def load_matched_cases(experiment, archive, manifest):
    panel = manifest["panel"]
    with np.load(experiment / manifest["calendar_file"]) as calendar:
        if not np.array_equal(calendar["lead"], LEADS):
            raise ValueError("Expected the model's five daily leads")
        indexes = calendar["target_index"]
        targets = calendar["oos_dates"][indexes.clip(min=0)]
        run_dates = targets[:, 0]
        consecutive = (targets == run_dates[:, None] + (LEADS - 1) * np.timedelta64(1, "D"))
        eligible = np.flatnonzero(((indexes >= 0) & consecutive).all(axis=1))
        observed_dates = calendar["observation_dates"]

    rows, ensembles = [], []
    for path in sorted(archive.glob("????-??.nc")):
        month = np.datetime64(path.stem, "M")
        candidates = eligible[run_dates[eligible].astype("datetime64[M]") == month]
        if not len(candidates):
            continue
        with xr.open_dataset(path, engine="netcdf4", decode_timedelta=True) as dataset:
            if dataset.attrs.get("source_dataset", dataset.attrs.get("dataset_id")) != IFS_DATASET:
                raise ValueError(f"{path}: unexpected IFS dataset")
            dates = dataset.indexes["init_time"]
            if not dates.is_unique or not (dates.values.astype("datetime64[M]") == month).all():
                raise ValueError(f"{path}: invalid monthly initialization timestamps")
            positions = dates.get_indexer(run_dates[candidates])
            present = positions >= 0
            if not present.any():
                continue
            daily = daily_ensemble(dataset.isel(init_time=positions[present]), panel)
        complete = np.isfinite(daily).all(axis=(1, 2, 3, 4))
        matched = candidates[present][complete]
        if len(matched):
            rows.extend(matched)
            ensembles.append(daily[complete])
    if not rows:
        raise ValueError(f"No complete five-day IFS runs match the model in {archive}")

    positions = np.searchsorted(observed_dates, targets[rows])
    if (positions >= len(observed_dates)).any() or not np.array_equal(observed_dates[positions], targets[rows]):
        raise ValueError("Matched target dates are missing from the ERA5 observations")
    observed = np.load(experiment / manifest["observations"]["path"], mmap_mode="r")[positions]
    if not np.isfinite(observed).all():
        raise ValueError("Matched ERA5 observations must be finite")
    return np.asarray(rows), run_dates[rows], np.concatenate(ensembles), observed


def mean_scores(paths, observed, rows=None):
    scores = np.zeros((len(METRICS), len(LEADS), observed.shape[-1]))
    for row, truth in zip(range(len(observed)) if rows is None else rows, observed, strict=True):
        draws = paths[row]
        if not np.isfinite(draws).all():
            raise ValueError(f"Nonfinite forecast for matched row {row}")
        for lead, (forecast, actual) in enumerate(zip(draws.swapaxes(0, 1), truth, strict=True)):
            scores[0, lead] += _energy_score(forecast, actual, beta=1)
            scores[1, lead] += _variogram_score(forecast, actual, gamma=0.5)
    return scores / len(observed)


def conditional_mean(model, observed, dates, origin_rows, target_rows):
    """Roll the linear mean forward with future centered innovations set to zero."""
    deterministic = model.deterministic_mean.evaluate(dates)
    daily_sd = model.dynamic_mean.scales_for(dates)
    centered = (observed - deterministic) / daily_sd
    order = model.dynamic_mean.order
    history = centered[origin_rows[:, None] + np.arange(1 - order, 1)].copy()
    points = np.full((*target_rows.shape, *model.schema.shape), np.nan)
    for lead, targets in enumerate(target_rows.T):
        valid = targets >= 0
        prediction = model.dynamic_mean.predict_next(history)
        points[valid, lead] = prediction[valid] * daily_sd[targets[valid]] + deterministic[targets[valid]]
        history[:, :-1] = history[:, 1:]
        history[:, -1] = prediction
    _floor_output(points, model.schema.variables, model.spec_.nonnegative_variables)
    return points


def load_points(experiment, manifest, rows, observed):
    """Reconstruct the conditional means from the annual fits used at each origin."""
    with np.load(experiment / manifest["calendar_file"]) as calendar:
        dates = pd.DatetimeIndex(calendar["observation_dates"], tz="UTC")
        origins = pd.DatetimeIndex(calendar["origins"][rows], tz="UTC")
        origin_rows = dates.get_indexer(origins)
        oos_rows = dates.get_indexer(pd.DatetimeIndex(calendar["oos_dates"], tz="UTC"))
        target_index = calendar["target_index"][rows]
        fit_years = calendar["fit_year"][rows]
    target_rows = oos_rows[target_index]
    if (origin_rows < 0).any() or (target_index < 0).any() or (target_rows < 0).any():
        raise ValueError("Matched origin or target dates are missing from the observation calendar")

    history = np.load(experiment / manifest["observations"]["path"])
    if not np.array_equal(history[target_rows], observed):
        raise ValueError("The deterministic and ensemble verification samples differ")
    panel = manifest["panel"]
    points = {}
    for family in MEANS:
        fits = manifest["variants"][f"{family}__independent"]["fits"]
        predictions = np.empty_like(observed)
        for year in np.unique(fit_years):
            use = fit_years == year
            artifact = fits[str(year)]["artifact"]
            model = WeatherModel.load(experiment / artifact)
            if list(model.schema.locations) != panel["locations"] or list(model.schema.variables) != panel["variables"]:
                raise ValueError(f"{artifact}: model axes differ from the observation axes")
            if model.training_end > origins[use].min():
                raise ValueError(f"{artifact}: fitting uses observations after the first origin")
            predictions[use] = conditional_mean(model, history, dates, origin_rows[use], target_rows[use])
        if not np.isfinite(predictions).all():
            raise ValueError(f"{family}: nonfinite conditional means")
        points[family] = predictions
    return points


def point_scores(points, observed, *, pooled):
    axes = (0, 2) if pooled else 0
    errors = points.astype(np.float64, copy=False) - observed
    return np.stack((np.abs(errors).mean(axis=axes), np.sqrt(np.square(errors).mean(axis=axes))))


def percent_skill(scores, reference):
    if not np.isfinite(scores).all() or not np.isfinite(reference).all() or (reference <= 0).any():
        raise ValueError("Expected finite scores and strictly positive IFS reference scores")
    return 100 * (1 - scores / reference)


def score_marginals(paths, rows, ifs, observed, points, control, locations):
    """Return endpoint scores and select the examples by day-1 CRPS skill."""
    truth = observed[:, ENDPOINTS]
    model_crps = np.zeros(truth.shape[1:])
    ifs_crps = np.zeros_like(model_crps)
    ifs_endpoints = ifs[:, :, ENDPOINTS]
    for row, draws, actual in zip(rows, ifs_endpoints, truth, strict=True):
        for horizon, lead in enumerate(ENDPOINTS):
            model_crps[horizon] += _crps(paths[row, :, lead], actual[horizon])
            ifs_crps[horizon] += _crps(draws[:, horizon], actual[horizon])
    model = np.concatenate(((model_crps / len(rows))[None], point_scores(points[:, ENDPOINTS], truth, pooled=False)))
    reference = np.concatenate(((ifs_crps / len(rows))[None], point_scores(control[:, ENDPOINTS], truth, pooled=False)))
    skill = percent_skill(model, reference)

    selected = []
    for variable in range(truth.shape[-1]):
        order = sorted(range(len(locations)), key=lambda city: (-skill[0, 0, city, variable], locations[city]))
        selected.append((order[0], order[len(order) // 2], order[-1]))
    return model, reference, skill, selected


def randomized_pit(draws, actual, rng):
    actual = np.expand_dims(actual, 1)
    less = (draws < actual).sum(axis=1)
    equal = (draws == actual).sum(axis=1)
    return (less + rng.random(less.shape) * (equal + 1)) / (draws.shape[1] + 1)


def pit_histograms(paths, rows, observed, selected):
    """Compute randomized PIT bin fractions for the selected city and variable cases."""
    rng = np.random.default_rng(PIT_SEED)
    histograms = np.empty((len(ENDPOINTS), len(selected), len(ROLES), len(PIT_BINS) - 1))
    for horizon, lead in enumerate(ENDPOINTS):
        for variable, cities in enumerate(selected):
            for role, city in enumerate(cities):
                actual = observed[:, lead, city, variable]
                draws = paths[rows, :, lead, city, variable]
                pit = randomized_pit(draws, actual, rng)
                histograms[horizon, variable, role] = np.histogram(pit, bins=PIT_BINS)[0] / len(actual)
    return histograms


def date_columns(dates):
    return dict(n_initializations=len(dates), first_initialization=dates[0], last_initialization=dates[-1])


def pooled_records(scores, reference, metrics, variables, dates, benchmark):
    for variant, values in scores.items():
        skill = percent_skill(values, reference)
        for m, metric in enumerate(metrics):
            for v, variable in enumerate(variables):
                for h, lead in enumerate(LEADS):
                    yield dict(
                        variant=variant, benchmark=benchmark, metric=metric, variable=variable, horizon=lead,
                        model_score=values[m, h, v], ifs_score=reference[m, h, v], skill_percent=skill[m, h, v],
                        **date_columns(dates),
                    )


def marginal_records(model, reference, skill, selected, variables, locations, dates):
    for v, variable in enumerate(variables):
        roles = dict(zip(selected[v], ROLES, strict=True))
        for c, city in enumerate(locations):
            for m, metric in enumerate(MARGINAL_METRICS):
                for h, lead in enumerate(LEADS[ENDPOINTS]):
                    yield dict(
                        variant=FOCUS, benchmark="IFS ENS" if metric == "crps" else "IFS ENS control",
                        metric=metric, variable=variable, location=city, example=roles.get(c, ""), horizon=lead,
                        model_score=model[m, h, c, v], ifs_score=reference[m, h, c, v],
                        skill_percent=skill[m, h, c, v], **date_columns(dates),
                    )


def generate_results(experiment, archive, output_dir):
    manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
    panel = manifest["panel"]
    variables, locations = panel["variables"], panel["locations"]
    if manifest["status"] != "complete" or panel["timezone"] != "UTC":
        raise ValueError("Expected a complete UTC model experiment")
    if set(variables) != {"t2m", "ssrd", "ws100"} or len(locations) != 15:
        raise ValueError("Expected the three-variable, 15-city experiment panel")

    rows, dates, ifs, observed = load_matched_cases(experiment, archive, manifest)
    control, ensemble = ifs[:, 0], ifs[:, 1:]
    print(f"Matched {len(rows):,} complete 00 UTC IFS runs from {dates[0]} to {dates[-1]}", flush=True)
    benchmark_scores = mean_scores(ensemble, observed)
    probabilistic = {}
    for variant in VARIANTS:
        print(f"Scoring {variant}", flush=True)
        path = experiment / manifest["variants"][variant]["rolling_path"]
        paths = np.load(path, mmap_mode="r")
        if paths.shape[1:] != (MODEL_MEMBERS, *observed.shape[1:]):
            raise ValueError(f"{path}: expected {MODEL_MEMBERS} members and the verification axes")
        probabilistic[variant] = mean_scores(paths, observed, rows=rows)

    print("Reconstructing conditional means and scoring the city examples", flush=True)
    points = load_points(experiment, manifest, rows, observed)
    control_scores = point_scores(control, observed, pooled=True)
    deterministic = {family: point_scores(values, observed, pooled=True) for family, values in points.items()}
    focus_paths = np.load(experiment / manifest["variants"][FOCUS]["rolling_path"], mmap_mode="r")
    marginal = score_marginals(focus_paths, rows, ensemble, observed, points[FOCUS_MEAN], control, locations)
    model_histograms = pit_histograms(focus_paths, rows, observed, marginal[3])
    ifs_histograms = pit_histograms(ensemble, slice(None), observed, marginal[3])

    pooled = pd.DataFrame([
        *pooled_records(probabilistic, benchmark_scores, METRICS, variables, dates, "IFS ENS"),
        *pooled_records(deterministic, control_scores, POINT_METRICS, variables, dates, "IFS ENS control"),
    ])
    city = pd.DataFrame(marginal_records(*marginal, variables, locations, dates))

    from .ifs_results_latex import write_results

    write_results(output_dir, experiment.name, pooled, city, model_histograms, ifs_histograms, variables)
