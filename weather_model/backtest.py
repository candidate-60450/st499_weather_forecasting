from dataclasses import dataclass
import logging
from math import ceil
from time import perf_counter

import numpy as np
import pandas as pd

from .data import PanelSchema, WeatherPanel, model_date, model_days
from .model import WeatherModel
from .prediction import advance_to, initial_state, predict
from .specification import ModelSpec, integer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BacktestResult:
    """Rolling forecasts and optional (simulation, lead, location, variable) arrays by origin."""

    schema: PanelSchema
    predictions: pd.DataFrame
    fits: pd.DataFrame
    paths: dict[pd.Timestamp, np.ndarray] | None = None


def _fixed_orders(model):
    orders = model.dynamic_mean.orders
    axes = {"ar": ["location", "variable"], "var": ["location"], "mar": [], "joint_var": []}
    keys = axes[model.spec_.dynamic_mean]
    return orders.set_index(keys) if keys else orders


def backtest(model_or_spec, panel, *, horizon, start=None, end=None, policy=None,
             training_start=None, training_window=None, forecast_every=1, refit_every=1,
             hold_orders=False, n_simulations=1000, batch_size=128, seed=123,
             intervals=(0.9, 0.95), return_paths=False):
    """Generate rolling forecasts using a fixed, expanding, or rolling fit.

    The first training window selects orders for every enabled stage. Later
    windows refit parameters at those orders. hold_orders is accepted for
    compatibility with callers that requested fixed orders explicitly.

    Set return_paths=True to retain the joint ensemble at every forecast origin.
    """
    if not isinstance(panel, WeatherPanel):
        panel = WeatherPanel.from_city_data(panel)
    horizon = integer(horizon, "horizon", 1)
    forecast_every = integer(forecast_every, "forecast_every", 1)
    refit_every = integer(refit_every, "refit_every", 1)
    intervals = tuple(float(level) for level in intervals)
    policy = policy or ("fixed" if isinstance(model_or_spec, WeatherModel) else "expanding")
    forecast_rows, fits = [], []
    paths = {} if return_paths else None
    if policy == "fixed" and isinstance(model_or_spec, WeatherModel):
        model = model_or_spec
        default_start = model.training_end
        if training_start is not None or training_window is not None or hold_orders:
            raise ValueError("A fixed fit uses the fitted model's training settings")
        state = initial_state(model)
    elif policy in ("expanding", "rolling") and isinstance(model_or_spec, ModelSpec):
        model = None
        state = None
        default_start = None
        if policy == "rolling":
            training_window = integer(training_window, "training_window", 1)
        elif training_window is not None:
            raise ValueError("training_window requires a rolling policy")
    else:
        raise ValueError("Pass a fitted model for fixed backtesting or a ModelSpec for refitting")

    timezone = panel.schema.timezone
    if start is None and default_start is None:
        raise ValueError("Refitting backtests require a first forecast origin")
    first = model_date(default_start if start is None else start, timezone)
    last = model_date(panel.dates[-1] if end is None else end, timezone)
    if first > last or last > panel.dates[-1]:
        raise ValueError("Backtest origins must fall in order and within the observed calendar")
    earliest = model_date(panel.dates[0] if training_start is None else training_start, timezone)
    if policy != "fixed" and (first < earliest or earliest < panel.dates[0]):
        raise ValueError("training_start must be observed and on or before the first origin")
    origins = model_days(first, last)
    report_every = ceil(len(origins) / 10)
    started = perf_counter()
    logger.info("Starting %s backtest from %s to %s with %d forecasts at horizon %d",
                policy, first.date(), last.date(), len(origins[::forecast_every]), horizon)
    held_orders = held_regression_orders = None
    for step, origin in enumerate(origins):
        if step and step % report_every == 0:
            logger.info("Backtest processed %d/%d model days and generated %d forecasts",
                        step, len(origins), len(forecast_rows))
        refit = policy != "fixed" and step % refit_every == 0
        if refit:
            training_dates = model_days(earliest, origin)
            if policy == "rolling":
                if len(training_dates) < training_window:
                    raise ValueError("Not enough model days for the rolling training window")
                training_dates = training_dates[-training_window:]
            logger.debug("Refitting %s backtest model at origin %s", policy, origin.date())
            model = WeatherModel(model_or_spec)._fit(
                panel.window(training_dates), held_orders,
                fixed_regression_orders=held_regression_orders, log_level=logging.DEBUG,
            )
            if held_orders is None:
                held_orders = _fixed_orders(model)
                held_regression_orders = model._regression_orders()
            state = initial_state(model)
        if refit or (step == 0 and policy == "fixed"):
            fits.append(dict(training_start=model.training_dates[0], training_end=model.training_end,
                             selected_orders=model.dynamic_mean.orders.copy(),
                             regression_orders=model._regression_order_table()))
        if step % forecast_every:
            continue
        state = advance_to(model, state, origin, panel)
        result = predict(model, state, horizon, None, None, n_simulations, batch_size, seed, intervals, return_paths)
        rows = result.summary.reset_index()
        observed = panel.observations(result.dates, result.schema, allow_missing=True)
        rows["observed"] = observed.reshape(-1)
        rows.insert(0, "origin", origin)
        rows.insert(1, "training_start", model.training_dates[0])
        rows.insert(2, "training_end", model.training_end)
        forecast_rows.append(rows)
        if paths is not None:
            paths[origin] = result.paths
    result = BacktestResult(model.schema, pd.concat(forecast_rows, ignore_index=True), pd.DataFrame(fits), paths)
    logger.info("Finished %s backtest with %d forecasts and %d fit windows in %.1f s",
                policy, len(forecast_rows), len(fits), perf_counter() - started)
    return result
