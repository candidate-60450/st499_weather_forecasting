"""Independent Gaussian GARCH(1,1) residuals with matrix-shaped outputs.

The full vec covariance is diagonal, without a separability restriction on
the marginal variances. Row/column covariances sum over the other dimension.
"""

import logging
from copy import copy

import numpy as np
import pandas as pd
from arch import arch_model

from ..data import prepare_data_many
from ..random_streams import gaussian_rng
from .matrix import MatrixGARCH

logger = logging.getLogger(__name__)


class IndependentGARCH:
    model_name = "Independent GARCH(1,1)"
    output_name = "univariate_garch"
    _date_position = MatrixGARCH._date_position
    correlation_at = MatrixGARCH.correlation_at
    correlation_series = MatrixGARCH.correlation_series
    diagnostics = MatrixGARCH.diagnostics

    def __init__(self, maxiter=450, demean=False, rescale=True):
        if isinstance(maxiter, bool) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
            raise ValueError("UNIVARIATE_GARCH maxiter must be a positive integer")
        self.maxiter, self.demean, self.rescale = maxiter, demean, rescale

    def fit(self, *variables, variable_names=None, align="inner", missing="raise", transform="none"):
        x, index, cities = prepare_data_many(*variables, align=align, missing=missing, transform=transform)
        t, m, n = x.shape
        self.time_index_ = pd.DatetimeIndex(index)
        self.location_names_ = cities
        self.variable_names_ = list(variable_names or [f"variable_{j}" for j in range(n)])
        if len(self.variable_names_) != n:
            raise ValueError("variable_names must match the input frames")
        self.mean_ = x.mean(axis=0) if self.demean else np.zeros((m, n))
        self.x_original_ = x - self.mean_
        self.scale_ = 1.0
        self.x_ = self.x_original_.copy()
        self.conditional_variances_ = np.empty_like(x)
        self.omega_ = np.empty((m, n))
        self.alpha_ = np.empty((m, n))
        self.beta_ = np.empty((m, n))
        self.fits_ = {}
        rows = []
        for i, city in enumerate(cities):
            logger.debug("Fitting GARCH margins for %s (location %d/%d)", city, i + 1, m)
            for j, variable in enumerate(self.variable_names_):
                y = self.x_original_[:, i, j]
                scale = float(np.sqrt(np.mean(y*y))) if self.rescale else 1.
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError(f"Cannot fit GARCH to zero/nonfinite series: {city}, {variable}")
                spec = arch_model(y/scale, mean="Zero", vol="GARCH", p=1, q=1,
                                  dist="normal", rescale=False)
                fit = spec.fit(disp="off", show_warning=False, options={"maxiter": self.maxiter})
                if fit.convergence_flag != 0:
                    # Retry boundary/poor-start failures with a persistent interior start.
                    retry = spec.fit(disp="off", show_warning=False, starting_values=np.array([
                        .05*np.mean((y/scale)**2), .05, .9]), options={"maxiter": self.maxiter})
                    if retry.convergence_flag == 0 or retry.loglikelihood > fit.loglikelihood:
                        fit = retry
                volatility = np.asarray(fit.conditional_volatility)*scale
                if not np.isfinite(volatility).all() or (volatility <= 0).any():
                    raise ValueError(f"Invalid fitted GARCH volatility: {city}, {variable}")
                params = fit.params
                self.omega_[i, j] = params["omega"] * scale**2
                self.alpha_[i, j] = params["alpha[1]"]
                self.beta_[i, j] = params["beta[1]"]
                self.conditional_variances_[:, i, j] = volatility**2
                self.fits_[(city, variable)] = fit
                rows.append(dict(city=city, variable=variable, mean=self.mean_[i, j],
                                 omega=self.omega_[i, j], alpha=self.alpha_[i, j], beta=self.beta_[i, j],
                                 converged=fit.convergence_flag == 0,
                                 loglikelihood=fit.loglikelihood-t*np.log(scale)))
        self.parameters_ = pd.DataFrame(rows)
        self.converged_ = bool(self.parameters_["converged"].all())
        if not self.converged_:
            logger.warning("Some independent GARCH fits did not converge; see parameters.csv")
        self.loglikelihood_ = float(self.parameters_["loglikelihood"].sum())
        self.mean_nll_ = -self.loglikelihood_/t
        h = self.conditional_variances_
        self.conditional_volatilities_ = np.sqrt(h)
        self.standardized_residuals_ = self.x_original_/self.conditional_volatilities_
        self.marginal_standardized_residuals_ = self.standardized_residuals_
        self.residual_energy_ = pd.Series(np.sum(self.standardized_residuals_**2, axis=(1, 2)), index=self.time_index_)
        self.trace_ = pd.Series(h.sum(axis=(1, 2)), index=self.time_index_)
        self.row_covariances_ = np.eye(m)[None, :, :]*h.sum(axis=2)[:, :, None]
        self.column_covariances_ = np.eye(n)[None, :, :]*h.sum(axis=1)[:, :, None]
        self.row_correlations_ = np.broadcast_to(np.eye(m), (t, m, m)).copy()
        self.column_correlations_ = np.broadcast_to(np.eye(n), (t, n, n)).copy()
        return self

    def parameter_summary(self):
        return self.parameters_.set_index(["city", "variable"])

    def covariance_at(self, date=-1):
        h = self.conditional_variances_[self._date_position(date)]
        return np.diag(h.T.reshape(-1))  # column-major vec, as in Matrix GARCH

    def forecast_one_step(self):
        h = self.omega_ + self.alpha_*self.x_[-1]**2 + self.beta_*self.conditional_variances_[-1]
        return {
            "row_covariance": pd.DataFrame(np.diag(h.sum(axis=1)), index=self.location_names_, columns=self.location_names_),
            "column_covariance": pd.DataFrame(np.diag(h.sum(axis=0)), index=self.variable_names_, columns=self.variable_names_),
            "row_correlation": pd.DataFrame(np.eye(len(h)), index=self.location_names_, columns=self.location_names_),
            "column_correlation": pd.DataFrame(np.eye(h.shape[1]), index=self.variable_names_, columns=self.variable_names_),
            "vector_covariance": np.diag(h.T.reshape(-1)),
            "conditional_variances": pd.DataFrame(h, index=self.location_names_, columns=self.variable_names_),
            "total_variance": float(h.sum()),
        }

    def simulate(self, horizon, n_simulations, random_state):
        rng = gaussian_rng(random_state)
        x = np.broadcast_to(self.x_[-1], (n_simulations,)+self.mean_.shape).copy()
        h = np.broadcast_to(self.conditional_variances_[-1], x.shape).copy()
        paths = np.empty((n_simulations, horizon)+self.mean_.shape)
        for step in range(horizon):
            h = self.omega_ + self.alpha_*x*x + self.beta_*h
            x = rng.standard_normal(x.shape)*np.sqrt(h)
            paths[:, step] = x + self.mean_
        return paths

    def advance(self, observed_input, date):
        h = self.omega_ + self.alpha_*self.x_[-1]**2 + self.beta_*self.conditional_variances_[-1]
        self.conditional_variances_ = h[None, :, :]
        self.x_ = (observed_input-self.mean_)[None, :, :]
        self.time_index_ = pd.DatetimeIndex([date])
        self.trace_ = pd.Series([h.sum()], index=self.time_index_)


def fit(frames, variables, options):
    return IndependentGARCH(**options).fit(*frames, variable_names=variables, align="strict")


def terminal(fitted):
    model = copy(fitted)
    keys = ("mean_", "omega_", "alpha_", "beta_", "location_names_", "variable_names_")
    model.__dict__ = {key: getattr(fitted, key) for key in keys}
    model.x_ = fitted.x_[-1:].copy()
    model.conditional_variances_ = fitted.conditional_variances_[-1:].copy()
    model.time_index_ = fitted.time_index_[-1:]
    return model
