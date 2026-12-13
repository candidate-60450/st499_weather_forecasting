from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS

from .seasonal_covariance import calendar_days, fit_seasonal_covariance
from .selection import select_regression


def _daily_variance(resid):
    if not isinstance(resid.index, pd.DatetimeIndex):
        raise ValueError("resid must have a DatetimeIndex.")

    # Remove February 29 and missing observations
    resid = resid.dropna()
    resid = resid[~(
        (resid.index.month == 2) &
        (resid.index.day == 29)
    )]

    # Calendar day index, adjusted for leap years
    doy = resid.index.dayofyear.to_numpy()
    leap_adjustment = (
        resid.index.is_leap_year & (doy > 59)
    )
    doy = doy - leap_adjustment.astype(int)

    # Empirical daily variance: E[resid² | day of year]
    daily_variance = (
        pd.Series(resid.to_numpy() ** 2, index=doy)
        .groupby(level=0)
        .mean()
        .reindex(range(1, 366))
    )

    if daily_variance.isna().any():
        raise ValueError(
            "Insufficient data: some calendar days are missing."
        )

    return resid, doy, daily_variance


def _variance_basis(index, order):
    t = np.arange(1, 366)
    columns = {"c_0": 1.0}

    for k in range(1, order + 1):
        angle = 2 * np.pi * k * t / 365.0
        columns[f"cos_{k}"] = np.cos(angle)
        columns[f"sin_{k}"] = np.sin(angle)

    return pd.DataFrame(columns, index=index)


def estimate_seasonal_variance(
    resid: pd.Series,
    fourier_order: int = 3
) -> dict:
    """Fit a Fourier series to empirical daily squared residuals (Benth, 2012)."""
    if fourier_order < 0:
        raise ValueError("fourier_order must be non-negative.")
    resid, doy, daily_variance = _daily_variance(resid)
    model = OLS(daily_variance, _variance_basis(daily_variance.index, fourier_order)).fit()

    # Map fitted seasonal variance back to each observation
    seasonal_variance = pd.Series(
        model.fittedvalues.reindex(doy).to_numpy(),
        index=resid.index
    )

    # Ensure strictly positive variance
    if (seasonal_variance <= 0).any():
        raise ValueError("Fitted seasonal variance must be positive.")

    # Standardize residuals eps_t / sigma_d
    standardized_resid = resid / np.sqrt(seasonal_variance)

    return {
        "fourier_order": fourier_order,
        "daily_variance": daily_variance,
        "seasonal_variance":seasonal_variance,
        "standardized_series": standardized_resid,
        "fitted_variance": model.fittedvalues,
        "coefficients": model.params,
        "r_squared": model.rsquared,
        "ols_result": model
    }


@dataclass(frozen=True)
class SeasonalScale:
    method: str
    factors: np.ndarray
    diagnostics: dict
    orders: dict = field(default_factory=dict)
    scores: pd.DataFrame = field(default_factory=pd.DataFrame)

    @classmethod
    def fit(cls, residuals, dates, schema, spec, fixed_orders=None):
        if spec.seasonal_scale == "fourier":
            configured_orders = spec.orders("variance_fourier_order", schema.variables)
            factors = np.empty((365, *schema.shape))
            coefficients, orders, tables = {}, {}, []
            for i, location in enumerate(schema.locations):
                for j, variable in enumerate(schema.variables):
                    series = pd.Series(residuals[:, i, j], index=dates)
                    key = (location, variable)
                    order = configured_orders[j] if fixed_orders is None else fixed_orders[key]
                    settings = spec.selection_for("variance_fourier", variable) if fixed_orders is None else None
                    try:
                        if settings is None:
                            fitted = estimate_seasonal_variance(series, order)
                            variance, params = fitted["fitted_variance"], fitted["coefficients"]
                        else:
                            _, _, daily = _daily_variance(series)
                            basis = _variance_basis(daily.index, settings["max_order"])
                            order, fitted_params, scores = select_regression(
                                daily.to_numpy(), lambda k: basis.iloc[:, :1 + 2*k], settings, positive=True)
                            design = basis.iloc[:, :1 + 2*order]
                            variance = design.to_numpy() @ fitted_params
                            params = pd.Series(fitted_params, index=design.columns)
                            tables.append(scores.assign(stage="variance_fourier", location=location,
                                                        variable=variable))
                    except ValueError as exc:
                        detail = f"order {order}" if settings is None else f"search through order {settings['max_order']}"
                        raise ValueError(f"Variance Fourier fit for location {location!r}, variable {variable!r}, "
                                         f"{detail}, training window {dates[0].date()} to {dates[-1].date()}: {exc}") from exc
                    factors[:, i, j] = np.sqrt(variance)
                    coefficients[key] = params
                    orders[key] = order
            return cls("fourier", factors, {"coefficients": coefficients}, orders,
                       pd.concat(tables, ignore_index=True) if tables else pd.DataFrame())

        factors, diagnostics = [], {}
        for i, location in enumerate(schema.locations):
            frame = pd.DataFrame(residuals[:, i], index=dates, columns=schema.variables).dropna()
            fitted = fit_seasonal_covariance(frame, spec.bandwidth)
            factors.append(fitted["cholesky"])
            diagnostics[location] = {key: fitted[key] for key in ("counts", "ridge")}
        return cls("kernel", np.stack(factors, axis=1), diagnostics)

    def standardize(self, values, dates):
        factors = self.factors[calendar_days(dates)]
        if self.method == "fourier":
            return values / factors
        return np.linalg.solve(factors, values[..., None])[..., 0]

    def restore(self, values, dates):
        factors = self.factors[calendar_days(dates)]
        if self.method == "fourier":
            return values * factors
        return (factors @ values[..., None])[..., 0]
