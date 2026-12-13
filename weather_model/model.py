from copy import deepcopy
from dataclasses import dataclass, replace
import logging
from time import perf_counter

import numpy as np
import pandas as pd

from .data import WeatherPanel, model_days
from .deterministic_mean import DeterministicMean
from .dynamic_mean import MeanFit, fit_dynamic_mean
from .scale_models import ScaleFit
from .seasonal_covariance import calendar_days, fit_anomaly_sd
from .seasonal_scale import SeasonalScale
from .specification import ModelSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _MeanStages:
    deterministic: DeterministicMean
    dynamic: MeanFit
    seasonal: SeasonalScale
    standardized_residuals: np.ndarray
    history: np.ndarray


class WeatherModel:
    """Fit and forecast a daily weather panel with a composed model."""

    # NOTE: Not sure if I want to have a default spec, leaves ambiguity
    def __init__(self, spec=None):
        if spec is not None and not isinstance(spec, ModelSpec):
            raise TypeError("spec must be a ModelSpec")
        self.spec = ModelSpec() if spec is None else deepcopy(spec)

    def fit(self, panel:WeatherPanel):
        """Fit from a WeatherPanel or a mapping of location IDs to daily frames."""
        return self._fit(panel)

    def _fit(self, panel, fixed_orders=None, *, fixed_regression_orders=None, log_level=logging.INFO):
        if not isinstance(panel, WeatherPanel):
            panel = WeatherPanel.from_city_data(panel)
        schema, dates = panel.schema, panel.dates

        # NOTE: Why is the copy needed here?
        spec = deepcopy(self.spec)
        spec.validate_schema(schema)
        started = perf_counter()
        logger.log(log_level, "Fitting weather model on %d days, %d locations and %d variables (%s to %s)",
                   len(dates), *schema.shape, dates[0].date(), dates[-1].date())
        values = panel.observations(model_days(dates[0], dates[-1]))
        logger.log(log_level, "Estimating trend and seasonal mean")
        held = {} if fixed_regression_orders is None else fixed_regression_orders
        deterministic = DeterministicMean.fit(values, dates, schema, spec, held)
        stages = self._fit_mean(values, dates, schema, deterministic, fixed_orders,
                                variance_orders=held.get("variance_fourier"), log_level=log_level)
        self._fit_scale(stages, dates, schema, log_level=log_level)
        logger.log(log_level, "Finished fitting weather model in %.1f s", perf_counter() - started)
        return self

    def _fit_mean(self, values, dates, schema, deterministic, fixed_orders=None, *,
                  variance_orders=None, log_level=logging.INFO):
        spec = self.spec
        if spec.selection is not None and fixed_orders is None and spec.max_lag >= len(dates):
            raise ValueError("max_lag leaves no training responses")
        centered = values - deterministic.evaluate(dates)
        logger.log(log_level, "Fitting %s dynamic mean", spec.dynamic_mean.upper())
        if spec.selection is not None and fixed_orders is None:
            logger.log(log_level, "Selecting lag orders by %s (maximum lag %d)",
                       spec.selection.upper(), spec.max_lag)
        if spec.mar_seasonal_sd:
            anomaly_sd = fit_anomaly_sd(centered, dates, spec.bandwidth)
            daily_sd = anomaly_sd[calendar_days(dates)]
            centered /= daily_sd
        dynamic, residuals = fit_dynamic_mean(centered, dates, schema, spec, fixed_orders)
        if spec.mar_seasonal_sd:
            dynamic = replace(dynamic, anomaly_sd=anomaly_sd)
            residuals = residuals * daily_sd
        aligned = residuals[dynamic.order:]
        if not len(aligned) or not np.isfinite(aligned).all():
            raise ValueError("The dynamic mean must produce finite aligned residuals")
        logger.log(log_level, "Estimating seasonal scale (%s)", spec.seasonal_scale)
        seasonal = SeasonalScale.fit(residuals, dates, schema, spec, variance_orders)
        residual_dates = dates[dynamic.order:]
        standardized = seasonal.standardize(aligned, residual_dates)
        history = centered[len(dates) - dynamic.order:].copy()
        return _MeanStages(deterministic, dynamic, seasonal, standardized, history)

    def _fit_scale(self, stages, dates, schema, *, log_level=logging.INFO):
        spec = deepcopy(self.spec)
        spec.validate_schema(schema)
        logger.log(log_level, "Fitting conditional scale (%s)", spec.scale_model)
        residual_dates = dates[stages.dynamic.order:]
        scale = ScaleFit.fit(stages.standardized_residuals, residual_dates, schema, spec)
        self.spec_, self.schema, self.training_dates = spec, deepcopy(schema), dates
        self.deterministic_mean, self.dynamic_mean = stages.deterministic, stages.dynamic
        self.seasonal_scale, self.scale_model, self._history = stages.seasonal, scale, stages.history
        return self

    def _require_fit(self):
        if not hasattr(self, "training_dates"):
            raise ValueError("Fit the WeatherModel first")

    @property
    def training_end(self):
        self._require_fit()
        return self.training_dates[-1]

    def _regression_orders(self):
        orders = dict(self.deterministic_mean.orders)
        if self.seasonal_scale.method == "fourier":
            orders["variance_fourier"] = self.seasonal_scale.orders
        # Older artifacts store only the fixed orders in the specification.
        stages = ("trend", "mean_fourier")
        if self.seasonal_scale.method == "fourier":
            stages += ("variance_fourier",)
        for stage in stages:
            if not orders.get(stage):
                by_variable = self.spec_.orders(f"{stage}_order", self.schema.variables)
                orders[stage] = {(location, variable): order for location in self.schema.locations
                                 for variable, order in zip(self.schema.variables, by_variable)}
        return orders

    def _regression_order_table(self):
        rows = [(stage, location, variable, order) for stage, orders in self._regression_orders().items()
                for (location, variable), order in orders.items()]
        return pd.DataFrame(rows, columns=["stage", "location", "variable", "order"])

    @property
    def fit_summary(self):
        self._require_fit()
        scores = pd.concat([self.deterministic_mean.scores, self.seasonal_scale.scores], ignore_index=True)
        return deepcopy({
            "selected_orders": self.dynamic_mean.orders,
            "candidate_scores": self.dynamic_mean.scores,
            "regression_orders": self._regression_order_table(),
            "regression_candidate_scores": scores,
            "dynamic_mean_converged": self.dynamic_mean.converged,
            "dynamic_mean_diagnostics": self.dynamic_mean.diagnostics,
            "scale_converged": self.scale_model.converged,
            "scale_optimizer": self.scale_model.optimizer,
            "scale_loglikelihood": self.scale_model.loglikelihood,
            "scale_likelihood_basis": "seasonally_standardized_residuals",
            "seasonal_scale": self.seasonal_scale.diagnostics,
        })

    @property
    def parameters(self):
        self._require_fit()
        return deepcopy({
            "trend": self.deterministic_mean.trend_coefficients,
            "seasonal_mean": self.deterministic_mean.seasonal_coefficients,
            "dynamic_mean": self.dynamic_mean.parameters,
            "seasonal_scale": self.seasonal_scale.factors,
            "conditional_scale": self.scale_model.parameters,
        })

    def predict(self, *, horizon=None, end=None, origin=None, start=None, observations=None,
                n_simulations=1000, batch_size=128, seed=123, intervals=(0.9, 0.95), return_paths=False):
        """Forecast from origin with an optional observation bridge and central intervals."""
        from .prediction import advance_to, initial_state, predict

        state = advance_to(self, initial_state(self), origin, observations, log_level=logging.INFO)
        return predict(self, state, horizon, end, start, n_simulations, batch_size, seed,
                       intervals, return_paths, log_level=logging.INFO)

    def save(self, path):
        """Write a fitted artifact to a new directory."""
        from .persistence import save

        self._require_fit()
        return save(self, path)

    @classmethod
    def load(cls, path):
        """Restore a fitted artifact without re-estimating any stage."""
        from .persistence import load

        return load(cls, path)
