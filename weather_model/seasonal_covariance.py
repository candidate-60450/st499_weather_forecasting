"""Training-only, periodic Gaussian smoothing of per-day VAR covariances.

For each location, e_t = L(day_t) z_t, with L the lower Cholesky factor.
GARCH models z_t; its choice is independent of this seasonal transform.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def validate_seasonal_covariance_config(config):
    unknown = set(config) - {"enabled", "bandwidth"}
    if unknown:
        raise ValueError(f"Unknown SEASONAL_COVARIANCE settings: {sorted(unknown)}")
    if not isinstance(config.get("enabled", False), bool):
        raise ValueError("SEASONAL_COVARIANCE enabled must be a boolean")
    bandwidth = config.get("bandwidth", 15)
    if (isinstance(bandwidth, bool) or not isinstance(bandwidth, (int, float))
            or not np.isfinite(bandwidth) or bandwidth <= 0):
        raise ValueError("SEASONAL_COVARIANCE bandwidth must be finite and positive")


def calendar_days(dates):
    """Zero-based calendar day on the project's 365-day calendar."""
    dates = pd.DatetimeIndex(dates)
    if ((dates.month == 2) & (dates.day == 29)).any():
        raise ValueError("Seasonal covariance calendar excludes February 29")
    doy = dates.dayofyear.to_numpy()
    return doy - (dates.is_leap_year & (dates.month > 2)).astype(int) - 1


def fit_anomaly_sd(anomalies, dates, bandwidth):
    """Calendar-day sample SDs by city and variable, smoothing variance before taking roots."""
    days = calendar_days(dates)
    if np.bincount(days, minlength=365).min() < 2:
        raise ValueError("Seasonal MAR scaling needs at least two observations per calendar day")
    variance = np.stack([anomalies[days == day].var(axis=0, ddof=1) for day in range(365)])
    smoothed = gaussian_filter1d(variance, bandwidth, axis=0, mode="wrap", truncate=4)
    if not np.isfinite(smoothed).all() or (smoothed <= 0).any():
        raise ValueError("Seasonal MAR variances must be finite and positive")
    return np.sqrt(smoothed)


def fit_seasonal_covariance(residuals, bandwidth=15):
    """Match playground.ipynb: daily sample covariance, then wrapped smoothing.

    Each calendar day needs at least two complete training observations. A tiny
    ridge in correlation units is used only if a smoothed matrix is singular.
    """
    validate_seasonal_covariance_config({"bandwidth": bandwidth})
    residuals = residuals.dropna(how="all")
    x = residuals.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Seasonal covariance requires complete finite residual vectors")
    days = calendar_days(residuals.index)
    counts = np.bincount(days, minlength=365)
    if (counts < 2).any():
        raise ValueError("Seasonal covariance needs at least two observations per calendar day")
    raw = np.stack([np.atleast_2d(np.cov(x[days == day], rowvar=False, ddof=1))
                    for day in range(365)])
    covariance = gaussian_filter1d(raw, sigma=bandwidth, axis=0, mode="wrap", truncate=4.0)
    covariance = (covariance + covariance.swapaxes(-1, -2)) / 2
    scale = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Seasonal covariance has a nonpositive marginal variance")
    correlation = covariance / (scale[..., :, None] * scale[..., None, :])
    ridge = np.maximum(0, 1e-10 - np.linalg.eigvalsh(correlation)[:, 0])
    covariance += ridge[:, None, None] * np.eye(x.shape[1]) * scale[:, :, None]**2
    factors = np.linalg.cholesky(covariance)
    standardized = np.linalg.solve(factors[days], x[..., None])[..., 0]
    return {
        "method": "gaussian_kernel", "bandwidth": bandwidth,
        "variable_names": list(residuals.columns), "counts": counts,
        "raw_covariance": raw, "covariance": covariance, "cholesky": factors,
        "ridge": ridge,
        "standardized": pd.DataFrame(standardized, index=residuals.index, columns=residuals.columns),
    }


def seasonal_factors(result, dates):
    return result["seasonal_covariance"]["cholesky"][calendar_days(dates)]
