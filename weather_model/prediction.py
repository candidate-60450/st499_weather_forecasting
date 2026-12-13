from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
import logging
from math import ceil, prod
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from .data import PanelSchema, WeatherPanel, model_date, model_days
from .specification import integer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prediction:
    schema: PanelSchema
    origin: pd.Timestamp
    dates: pd.DatetimeIndex
    leads: np.ndarray
    summary: pd.DataFrame
    paths: np.ndarray | None


@dataclass(frozen=True)
class ForecastState:
    origin: pd.Timestamp
    history: np.ndarray
    scale: object


def initial_state(model):
    return ForecastState(model.training_end, model._history, model.scale_model.terminal)


def advance_to(model, state, origin, observations, *, log_level=logging.DEBUG):
    if origin is None:
        return state
    origin = model_date(origin, model.schema.timezone)
    if origin < state.origin:
        raise ValueError("origin precedes the fitted or filtered state")
    if origin == state.origin:
        return state
    if observations is None:
        raise ValueError("A later origin requires bridge observations")
    if not isinstance(observations, WeatherPanel):
        observations = WeatherPanel.from_city_data(observations)
    dates = model_days(state.origin, origin)[1:]
    logger.log(log_level, "Advancing forecast state through %d observed days to %s",
               len(dates), origin.date())
    centered = observations.observations(dates, model.schema) - model.deterministic_mean.evaluate(dates)
    daily_sd = model.dynamic_mean.scales_for(dates)
    centered /= daily_sd
    history = state.history.copy()
    scale = copy(state.scale)
    for i, date in enumerate(dates):
        residual = (centered[i] - model.dynamic_mean.predict_next(history)) * daily_sd[i]
        standardized = model.seasonal_scale.standardize(residual[None], dates[i:i+1])[0]
        model.scale_model.advance(scale, standardized, date)
        if len(history):
            history[:-1] = history[1:]
            history[-1] = centered[i]
    return ForecastState(origin, history, scale)


def _dates(origin, start, horizon, end, timezone):
    if (horizon is None) == (end is None):
        raise ValueError("Supply exactly one of horizon or end")
    if start is None:
        start = model_days(origin, origin + pd.DateOffset(days=2))[1]
    else:
        start = model_date(start, timezone)
    if start <= origin:
        raise ValueError("start must follow origin")
    if horizon is not None:
        horizon = integer(horizon, "horizon", 1)
        last = start + pd.DateOffset(days=horizon + horizon // 365)
        end = model_days(start, last)[horizon - 1]
    else:
        end = model_date(end, timezone)
        if end < start:
            raise ValueError("end must be on or after start")
    dates = model_days(origin, end)[1:]
    return dates, dates.get_loc(start)


def interval_label(level):
    return f"{level*100:.15g}"


def _intervals(intervals):
    levels = tuple(float(level) for level in intervals)
    labels = {interval_label(level) for level in levels}
    if any(not 0 < level < 1 for level in levels) or len(labels) != len(levels):
        raise ValueError("intervals must contain distinct probabilities between zero and one")
    return levels


def _floor_output(values, variables, nonnegative_variables):
    for name in nonnegative_variables:
        column = values[..., variables.index(name)]
        np.maximum(column, 0.0, out=column)


def _paths(model, state, dates, start, seed, batch_size, destination, log_level):
    deterministic = model.deterministic_mean.evaluate(dates)
    daily_sd = model.dynamic_mean.scales_for(dates)
    order = model.dynamic_mean.order
    offsets = range(0, len(destination), batch_size)
    report_every = ceil(len(offsets) / 10)
    for batch, offset in enumerate(offsets, start=1):
        stop = min(offset + batch_size, len(destination))
        ids = range(offset, stop)
        innovations = model.scale_model.simulate(state.scale, len(dates), seed, ids, state.origin)
        innovations = model.seasonal_scale.restore(innovations, dates)
        history = np.broadcast_to(state.history, (len(ids), order, *model.schema.shape)).copy()
        for step in range(len(dates)):
            centered = model.dynamic_mean.predict_next(history) + innovations[:, step] / daily_sd[step]
            if not np.isfinite(centered).all():
                raise ValueError("Nonfinite simulated weather paths")
            if order:
                history[:, :-1] = history[:, 1:]
                history[:, -1] = centered
            if step >= start:
                destination[offset:stop, step - start] = centered * daily_sd[step] + deterministic[step]
        _floor_output(destination[offset:stop], model.schema.variables, model.spec_.nonnegative_variables)
        if batch % report_every == 0 and stop < len(destination):
            logger.log(log_level, "Simulated %d/%d forecast paths for origin %s",
                       stop, len(destination), state.origin.date())


@contextmanager
def _path_storage(shape, keep):
    if keep or prod(shape) * np.dtype(float).itemsize <= 64 * 1024**2:
        yield np.empty(shape)
    else:
        with TemporaryDirectory(prefix="weather-model-") as folder:
            paths = np.memmap(Path(folder) / "paths.bin", dtype=float, mode="w+", shape=shape)
            try:
                yield paths
            finally:
                paths._mmap.close()


def _summarize(paths, dates, leads, schema, levels):
    probabilities = [probability for level in levels for probability in ((1-level)/2, (1+level)/2)]
    columns = [f"{side}_{interval_label(level)}" for level in levels for side in ("lower", "upper")]
    rows = np.empty((len(dates), *schema.shape, 1 + len(columns)))
    for i in range(len(dates)):
        day = paths[:, i].copy()
        if not np.isfinite(day).all():
            raise ValueError("Nonfinite simulated weather paths")
        rows[i, ..., 0] = day.mean(axis=0)
        if probabilities:
            rows[i, ..., 1:] = np.quantile(day, probabilities, axis=0, overwrite_input=True).transpose(1, 2, 0)
    index = pd.MultiIndex.from_product((dates, schema.locations, schema.variables),
                                      names=("date", "location", "variable"))
    summary = pd.DataFrame(rows.reshape(len(index), -1), index=index, columns=["mean", *columns])
    summary.insert(0, "lead", np.repeat(leads, schema.shape[0] * schema.shape[1]))
    return summary


def predict(model, state, horizon, end, start, n_simulations, batch_size, seed, intervals, return_paths,
            *, log_level=logging.DEBUG):
    n_simulations = integer(n_simulations, "n_simulations", 1)
    batch_size = integer(batch_size, "batch_size", 1)
    seed = integer(seed, "seed")
    levels = _intervals(intervals)
    dates, first = _dates(state.origin, start, horizon, end, model.schema.timezone)
    leads = np.arange(first + 1, len(dates) + 1)
    returned_dates = dates[first:]
    started = perf_counter()
    logger.log(log_level, "Simulating %d forecast paths over %d model days from origin %s (batch size %d)",
               n_simulations, len(dates), state.origin.date(), batch_size)
    with _path_storage((n_simulations, len(returned_dates), *model.schema.shape), return_paths) as paths:
        _paths(model, state, dates, first, seed, batch_size, paths, log_level)
        logger.log(log_level, "Summarizing %d forecast paths for %d output days",
                   n_simulations, len(returned_dates))
        summary = _summarize(paths, returned_dates, leads, model.schema, levels)
    logger.log(log_level, "Finished forecast for origin %s in %.1f s",
               state.origin.date(), perf_counter() - started)
    return Prediction(model.schema, state.origin, returned_dates, leads, summary, paths if return_paths else None)
