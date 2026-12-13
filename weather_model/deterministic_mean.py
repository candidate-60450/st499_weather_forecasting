from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS

from .seasonal_covariance import calendar_days
from .selection import select_regression


def estimate_joint_mean(
    data: pd.Series,
    trend_order: int = 1,
    fourier_order: int = 1
) -> dict:
    """
    Estimation of the deterministic mean component.
    Estimated as OLS trend and seasonality component.
    """
    if trend_order < 0 or fourier_order < 0:
        raise ValueError("Orders must be non-negative.")

    if data.empty or data.isna().any():
        raise ValueError("Data must be non-empty without NaNs.")

    # Time in elapsed days
    if isinstance(data.index, pd.DatetimeIndex):
        t = np.asarray(
            (data.index - data.index[0]).total_seconds()
            / 86400.0
        )
    else:
        t = np.arange(len(data), dtype=float)

    # Center and scale trend time to [-1, 1] to prevent numerical issues
    t_center = (t.max() + t.min()) / 2
    t_scale = (t.max() - t.min()) / 2

    t_trend = (
        (t - t_center) / t_scale
        if t_scale > 0
        else np.zeros_like(t)
    )

    # Construct design matrix
    X = pd.DataFrame(index=data.index)

    # Polynomial trend
    for k in range(trend_order + 1):
        X[f"a_{k}"] = t_trend ** k

    # Harmonic terms for seasonality
    for j in range(1, fourier_order + 1):
        angle = 2 * np.pi * j * t / 365.0
        X[f"cos_{j}"] = np.cos(angle)
        X[f"sin_{j}"] = np.sin(angle)

    # OLS estimation
    model = OLS(data, X).fit()

    return {
        "trend_order": trend_order,
        "fourier_order": fourier_order,
        "t_center": t_center,
        "t_scale": t_scale,
        "time_origin": data.index[0],
        "fitted_values": model.fittedvalues,
        "residuals": model.resid,
        "coefficients": model.params,
        "r_squared": model.rsquared,
        "ols_result": model
    }


def _elapsed(dates, origin):
    return np.asarray((dates.tz_localize(None) - origin.tz_localize(None)).days, dtype=float)


def _trend_basis(time, center, scale, order):
    scaled = (time - center) / scale if scale else np.zeros_like(time)
    return np.polynomial.polynomial.polyvander(scaled, order)


def _seasonal_basis(days, order):
    angles = days[:, None] * (2 * np.pi * np.arange(1, order + 1) / 365)
    return np.concatenate((np.cos(angles), np.sin(angles)), axis=1)


def _coefficients(basis, values):
    coefficients, _, rank, _ = np.linalg.lstsq(basis, values, rcond=None)
    if rank < basis.shape[1]:
        raise ValueError("Deterministic mean design is rank deficient")
    return coefficients


def _fit_stage(values, basis_for_order, stage, schema, spec, fixed_orders, *, fourier=False):
    matrices, scores, orders = [], [], {}
    residuals = np.empty_like(values)
    configured_orders = spec.orders(f"{stage}_order", schema.variables)
    for j, (variable, configured_order) in enumerate(zip(schema.variables, configured_orders)):
        settings = spec.selection_for(stage, variable) if fixed_orders is None else None
        keys = [(location, variable) for location in schema.locations]
        applied_orders = ([configured_order] * len(keys) if fixed_orders is None
                          else [fixed_orders[key] for key in keys])
        if settings is None and len(set(applied_orders)) == 1:
            order = applied_orders[0]
            basis = basis_for_order(order)
            coefficients = _coefficients(basis, values[:, :, j])
            residuals[:, :, j] = values[:, :, j] - basis @ coefficients
            matrices.append(coefficients)
            orders.update(dict.fromkeys(keys, order))
            continue

        columns = []
        for i, key in enumerate(keys):
            series = values[:, i, j]
            try:
                if fixed_orders is None:
                    order, coefficients, table = select_regression(series, basis_for_order, settings)
                    scores.append(table.assign(stage=stage, location=key[0], variable=variable))
                else:
                    order = applied_orders[i]
                    coefficients = _coefficients(basis_for_order(order), series)
            except ValueError as exc:
                raise ValueError(f"{stage} fit for location {key[0]!r}, variable {variable!r}: {exc}") from exc
            residuals[:, i, j] = series - basis_for_order(order) @ coefficients
            orders[key] = order
            columns.append(coefficients)

        width = max(len(column) for column in columns)
        padded = np.zeros((width, len(columns)))
        for i, column in enumerate(columns):
            if fourier:
                harmonics = len(column) // 2
                padded[:harmonics, i] = column[:harmonics]
                padded[width // 2:width // 2 + harmonics, i] = column[harmonics:]
            else:
                padded[:len(column), i] = column
        matrices.append(padded)
    return tuple(matrices), residuals, orders, scores


@dataclass(frozen=True)
class DeterministicMean:
    origin: object
    center: float
    scale: float
    trend_coefficients: tuple
    seasonal_coefficients: tuple
    orders: dict = field(default_factory=dict)
    scores: pd.DataFrame = field(default_factory=pd.DataFrame)
    use_calendar_days: bool = True

    @classmethod
    def fit(cls, values, dates, schema, spec, fixed_orders=None):
        origin = dates[0]
        time = _elapsed(dates, origin)
        days = calendar_days(dates)
        center = scale = float(time[-1] / 2)
        held = {} if fixed_orders is None else fixed_orders
        trend, detrended, trend_orders, trend_scores = _fit_stage(
            values, lambda order: _trend_basis(time, center, scale, order),
            "trend", schema, spec, held.get("trend"))
        seasonal, _, seasonal_orders, seasonal_scores = _fit_stage(
            detrended, lambda order: _seasonal_basis(days, order),
            "mean_fourier", schema, spec, held.get("mean_fourier"), fourier=True)
        tables = trend_scores + seasonal_scores
        return cls(origin, center, scale, trend, seasonal,
                   {"trend": trend_orders, "mean_fourier": seasonal_orders},
                   pd.concat(tables, ignore_index=True) if tables else pd.DataFrame())

    def evaluate(self, dates):
        time = _elapsed(dates, self.origin)
        days = calendar_days(dates) if self.use_calendar_days else time
        return np.stack([
            np.einsum("tk,kl->tl", _trend_basis(time, self.center, self.scale, len(trend) - 1), trend)
            + np.einsum("tk,kl->tl", _seasonal_basis(days, len(seasonal) // 2), seasonal)
            for trend, seasonal in zip(self.trend_coefficients, self.seasonal_coefficients)
        ], axis=-1)
