"""Intercept-free OLS VARs fitted per location or across the whole panel."""

from dataclasses import dataclass
import logging

import numpy as np
import pandas as pd

from . import MeanFit, score_table
from ..data import prepare_data_many
from ..selection import CandidateFit, information_criteria, select, validate_selection

logger = logging.getLogger(__name__)


class VectorAutoregression:
    def __init__(self, order=1, selection=None, max_lag=None):
        if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
            raise ValueError("VAR order must be a positive integer")
        validate_selection(selection, max_lag)
        self.order = self.requested_order = order
        self.selection, self.max_lag = selection, max_lag

    @staticmethod
    def _ols(x, order, start):
        t, n = x.shape
        if t - start <= order * n:
            raise ValueError("Insufficient observations for the requested VAR order/max_lag")
        design = np.concatenate([x[start-l:t-l] for l in range(1, order+1)], axis=1)
        target = x[start:]
        coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        if rank < order * n:
            raise ValueError("VAR lag design is rank deficient")
        return coefficients, design @ coefficients, target - design @ coefficients, rank

    def fit(self, *variables, variable_names=None):
        x, index, cities = prepare_data_many(*variables, align="strict")
        t, m, n = x.shape
        orders = []
        selection_rows = []
        for i, city in enumerate(cities):
            if self.selection is None:
                orders.append(self.requested_order)
                continue
            scores = []
            for p in range(1, self.max_lag+1):
                try:
                    _, _, errors, _ = self._ols(x[:, i], p, self.max_lag)
                    scores.append(dict(city=city, order=p, **information_criteria(errors, p*n*n)))
                except ValueError as exc:
                    raise ValueError(f"VAR selection at {city!r}, order {p}: {exc}") from exc
            selected = min(scores, key=lambda row: row[self.selection])["order"]
            orders.append(selected)
            selection_rows.extend(dict(row, selected=row["order"] == selected) for row in scores)
        self.selected_orders_ = pd.Series(orders, index=cities, name="order", dtype=int)
        self.order_selection_ = pd.DataFrame(selection_rows)
        # A common zero-padded coefficient array keeps batched forecasting simple.
        self.order = max(orders)
        self.time_index_ = pd.DatetimeIndex(index)
        self.location_names_ = cities
        self.variable_names_ = list(variable_names or [f"variable_{j}" for j in range(n)])
        if len(self.variable_names_) != n:
            raise ValueError("variable_names must match the number of input frames")
        # coef_[city, lag, response variable, predictor variable].
        self.coef_ = np.zeros((m, self.order, n, n))
        self.fitted_values_ = np.full_like(x, np.nan)
        rows = []
        for i, city in enumerate(cities):
            p = orders[i]
            try:
                coefficients, fitted, errors, rank = self._ols(x[:, i], p, p)
            except ValueError as exc:
                raise ValueError(f"VAR at {city!r}: {exc}") from exc
            self.coef_[i, :p] = coefficients.reshape(p, n, n).transpose(0, 2, 1)
            self.fitted_values_[p:, i] = fitted
            companion = np.zeros((p*n, p*n))
            companion[:n] = np.concatenate(self.coef_[i, :p], axis=1)
            if p > 1:
                companion[n:, :-n] = np.eye((p-1)*n)
            radius = float(np.max(np.abs(np.linalg.eigvals(companion))))
            sse = float(np.sum(errors**2))
            rows.append(dict(city=city, order=p, rank=rank, sse=sse, spectral_radius=radius,
                             selection=self.selection, max_lag=self.max_lag))
            if radius >= 1:
                logger.warning("Fitted VAR at %s is not stationary: spectral radius %.6f", city, radius)
        self.residuals_ = x - self.fitted_values_
        self.fit_statistics_ = pd.DataFrame(rows)
        return self

    # NOTE: Don't understand this method's implementation, but seems clear it is for prediction
    def predict_next(self, history):
        """History [..., lag, city, variable], oldest first, including simulation batches."""
        history = np.asarray(history)
        if history.shape[-3] < self.order:
            raise ValueError("VAR prediction needs at least order history matrices")
        return sum(np.einsum("cij,...cj->...ci", self.coef_[:, lag-1],
                             history[..., -lag, :, :]) for lag in range(1, self.order+1))

    def parameter_summary(self):
        return pd.DataFrame([
            dict(city=city, lag=lag+1, response=response, predictor=predictor,
                 estimate=self.coef_[i, lag, j, k])
            for i, city in enumerate(self.location_names_)
            for lag in range(int(self.selected_orders_.loc[city]))
            for j, response in enumerate(self.variable_names_)
            for k, predictor in enumerate(self.variable_names_)])


@dataclass(frozen=True)
class JointVectorAutoregression:
    coefficients: np.ndarray

    @property
    def order(self):
        return len(self.coefficients)

    def predict_next(self, history):
        panel_shape = history.shape[-2:]
        lags = history[..., -self.order:, :, :][..., ::-1, :, :]
        design = lags.reshape(*history.shape[:-3], -1)
        fitted = design @ self.coefficients.reshape(-1, self.coefficients.shape[-1])
        return fitted.reshape(*history.shape[:-3], *panel_shape)


def _evaluate(values, order, max_lag):
    _, _, residuals, _ = VectorAutoregression._ols(values, order, max_lag)
    return CandidateFit.gaussian(residuals, order * values.shape[1] ** 2, spherical=False)


def _fit_system(series, spec, fixed_order):
    """Select an order for one system and refit on all rows with enough history."""
    order, scores = int(spec.order), None
    if fixed_order is not None:
        order = fixed_order
    elif spec.selection is not None:
        max_lag = int(spec.max_lag)
        order, scores = select(range(1, max_lag + 1), spec.selection,
                               lambda p: _evaluate(series, p, max_lag))
        scores = scores.rename(columns={"candidate": "order"})
    coefficients, _, errors, rank = VectorAutoregression._ols(series, order, order)
    return order, scores, coefficients, errors, rank


def fit(values, dates, schema, spec, fixed_orders):
    locations, variables = schema.locations, schema.variables
    residuals = np.full_like(values, np.nan)
    groups, tables, fitted_coefficients = [], [], []
    for i, location in enumerate(locations):
        fixed_order = int(fixed_orders.loc[location, "order"]) if fixed_orders is not None else None
        order, scores, coefficients, errors, _ = _fit_system(values[:, i], spec, fixed_order)
        if scores is not None:
            tables.append(scores.assign(location=location))
        residuals[order:, i] = errors
        fitted_coefficients.append(coefficients.reshape(order, len(variables), len(variables)).transpose(0, 2, 1))
        groups.append((location, order))
    orders = pd.DataFrame(groups, columns=["location", "order"])
    predictor = VectorAutoregression(order=int(orders["order"].max()))
    predictor.location_names_, predictor.variable_names_ = list(locations), list(variables)
    predictor.selected_orders_ = orders.set_index("location")["order"]
    predictor.coef_ = np.zeros((len(locations), predictor.order, len(variables), len(variables)))
    for i, coefficients in enumerate(fitted_coefficients):
        predictor.coef_[i, :len(coefficients)] = coefficients
    return MeanFit(predictor, orders, score_table(tables), predictor.parameter_summary()), residuals


def fit_joint(values, dates, schema, spec, fixed_orders):
    dimension = len(schema.locations) * len(schema.variables)
    series = values.reshape(len(values), dimension)
    fixed_order = int(fixed_orders["order"].iloc[0]) if fixed_orders is not None else None
    order, scores, coefficients, errors, rank = _fit_system(series, spec, fixed_order)
    predictor = JointVectorAutoregression(coefficients.reshape(order, dimension, dimension))
    residuals = np.full_like(values, np.nan)
    residuals[order:] = errors.reshape(residuals[order:].shape)
    companion = np.zeros((order * dimension, order * dimension))
    companion[:dimension] = coefficients.T
    companion[dimension:, :-dimension] = np.eye((order - 1) * dimension)
    diagnostics = {"rank": int(rank), "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(companion))))}
    series_ids = [(city, variable) for city in schema.locations for variable in schema.variables]
    parameters = pd.DataFrame(
        [
            (lag + 1, *source, *target, predictor.coefficients[lag, i, j])
            for lag in range(order)
            for i, source in enumerate(series_ids)
            for j, target in enumerate(series_ids)
        ],
        columns=["lag", "predictor_location", "predictor_variable",
                 "response_location", "response_variable", "estimate"],
    )
    return MeanFit(predictor, pd.DataFrame({"order": [order]}),
                   scores if scores is not None else pd.DataFrame(), parameters,
                   diagnostics=diagnostics), residuals
