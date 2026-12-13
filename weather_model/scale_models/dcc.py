"""Per-location Gaussian DCC(1,1) with univariate GARCH(1,1) margins.

Two-step QMLE as in Engle (2002), doi:10.1198/073500102288618487.
Q[t] = (1-a-b) Qbar + a z[t-1] z[t-1]' + b Q[t-1], Q[0] = Qbar.
Each location has its own (a,b); locations are conditionally independent.
"""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .matrix import _correlation, njit
from .independent import IndependentGARCH
from .independent import terminal as marginal_terminal
from ..random_streams import gaussian_rng

logger = logging.getLogger(__name__)


@njit(cache=True)
def _dcc_filter(z, target, a, b):
    """Return Q, R, and Gaussian correlation NLL correction to marginal fits."""
    t, n = z.shape
    qs = np.empty((t, n, n))
    rs = np.empty_like(qs)
    q = target.copy()
    correction = 0.0
    for k in range(t):
        if k:
            q = (1-a-b)*target + a*np.outer(z[k-1], z[k-1]) + b*q
        d = np.sqrt(np.diag(q))
        r = q / np.outer(d, d)
        sign, logdet = np.linalg.slogdet(r)
        if sign <= 0:
            return qs, rs, np.inf
        correction += .5*(logdet + z[k] @ np.linalg.solve(r, z[k]) - z[k] @ z[k])
        qs[k], rs[k] = q, r
    return qs, rs, correction


class DCCGARCH(IndependentGARCH):
    model_name = "Per-location DCC-GARCH(1,1)"
    output_name = "dcc_garch"

    def __init__(self, maxiter=450, demean=False, rescale=True, n_starts=2, tol=1e-7):
        super().__init__(maxiter=maxiter, demean=demean, rescale=rescale)
        if isinstance(n_starts, bool) or not isinstance(n_starts, (int, np.integer)) or n_starts < 1:
            raise ValueError("DCC_GARCH n_starts must be a positive integer")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("DCC_GARCH tol must be finite and positive")
        self.n_starts, self.tol = n_starts, tol

    def fit(self, *variables, variable_names=None, align="inner", missing="raise", transform="none"):
        super().fit(*variables, variable_names=variable_names, align=align,
                    missing=missing, transform=transform)
        z = self.marginal_standardized_residuals_
        t, m, n = z.shape
        self.dcc_alpha_, self.dcc_beta_ = np.zeros(m), np.zeros(m)
        self.qbar_ = np.empty((m, n, n))
        self.q_ = np.empty((t, m, n, n))
        self.location_correlations_ = np.empty_like(self.q_)
        rows = []
        correction = 0.0
        for i, city in enumerate(self.location_names_):
            logger.debug("Fitting DCC correlations for %s (location %d/%d)", city, i + 1, m)
            zi = np.ascontiguousarray(z[:, i])
            target = zi.T @ zi / t
            try:
                np.linalg.cholesky(target)
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"DCC standardized residual target is singular at {city!r}") from exc
            self.qbar_[i] = target
            success, message = True, "One variable: correlation is identically one"
            a, b = 0.0, 0.0
            if n > 1:
                def objective(params):
                    if params.sum() > 1-1e-6:
                        return 1e10 + 1e6*(params.sum() - (1-1e-6))
                    return _dcc_filter(zi, target, params[0], params[1])[2] / t

                fits = []
                for start in range(self.n_starts):
                    if start < 3:
                        initial = ([.03, .95], [.1, .8], [.0, .0])[start]
                    else:
                        a0 = .005 + .195*((start*.61803398875) % 1)
                        b0 = (1-a0)*(.5 + .49*((start*.41421356237) % 1))
                        initial = [a0, b0]
                    fits.append(minimize(objective, initial, method="SLSQP",
                                         bounds=[(0, 1-1e-6)]*2,
                                         constraints=[{"type": "ineq", "fun": lambda v: 1-1e-6-v.sum()}],
                                         options={"maxiter": self.maxiter, "ftol": self.tol}))
                valid = [f for f in fits if np.isfinite(f.fun) and (f.x >= 0).all()
                         and f.x.sum() <= 1-1e-6+1e-10]
                if not valid:
                    raise ValueError(f"No valid DCC parameter fit at {city!r}")
                best = min(valid, key=lambda f: f.fun)
                a, b = best.x
                success, message = bool(best.success), str(best.message)
            qs, rs, loss = _dcc_filter(zi, target, a, b)
            self.dcc_alpha_[i], self.dcc_beta_[i] = a, b
            self.q_[:, i], self.location_correlations_[:, i] = qs, rs
            correction += loss
            rows.append(dict(city=city, dcc_alpha=a, dcc_beta=b, converged=success,
                             correlation_loglikelihood_adjustment=-loss, message=message))
            if not success:
                logger.warning("DCC fit did not converge at %s: %s", city, message)
        self.dcc_parameters_ = pd.DataFrame(rows)
        self.converged_ = bool(self.converged_ and self.dcc_parameters_.converged.all())
        self.loglikelihood_ -= correction
        self.mean_nll_ = -self.loglikelihood_ / t
        self._refresh_outputs()
        return self

    def _refresh_outputs(self):
        h = self.conditional_variances_
        self.conditional_volatilities_ = np.sqrt(h)
        z = self.x_ / self.conditional_volatilities_
        self.marginal_standardized_residuals_ = z
        self.location_covariances_ = (self.location_correlations_
                                     * self.conditional_volatilities_[..., :, None]
                                     * self.conditional_volatilities_[..., None, :])
        self.standardized_residuals_ = np.linalg.solve(
            np.linalg.cholesky(self.location_correlations_), z[..., None])[..., 0]
        self.residual_energy_ = pd.Series(np.sum(self.standardized_residuals_**2, axis=(1, 2)),
                                         index=self.time_index_)
        self.trace_ = pd.Series(h.sum(axis=(1, 2)), index=self.time_index_)
        m = h.shape[1]
        self.row_covariances_ = np.eye(m)[None]*h.sum(axis=2)[:, :, None]
        self.column_covariances_ = self.location_covariances_.sum(axis=1)
        self.row_correlations_ = _correlation(self.row_covariances_)
        self.column_correlations_ = _correlation(self.column_covariances_)

    @staticmethod
    def _vector_covariance(blocks):
        m, n, _ = blocks.shape
        covariance = np.zeros((m*n, m*n))
        for i in range(m):
            positions = i + m*np.arange(n)
            covariance[np.ix_(positions, positions)] = blocks[i]
        return covariance

    def covariance_at(self, date=-1):
        return self._vector_covariance(self.location_covariances_[self._date_position(date)])

    def variable_covariance_series(self, location, first, second):
        return self.location_covariances_[:, location, first, second]

    def parameter_summary(self):
        marginal = self.parameters_.assign(component="garch")
        correlation = self.dcc_parameters_.assign(component="dcc", variable="")
        return pd.concat([marginal, correlation], ignore_index=True).set_index(
            ["city", "component", "variable"])

    def _next_state(self, x, h, q):
        z = x / np.sqrt(h)
        a, b = self.dcc_alpha_[:, None, None], self.dcc_beta_[:, None, None]
        q = (1-a-b)*self.qbar_ + a*z[..., :, None]*z[..., None, :] + b*q
        h = self.omega_ + self.alpha_*x*x + self.beta_*h
        return h, q

    def forecast_one_step(self):
        h, q = self._next_state(self.x_[-1], self.conditional_variances_[-1], self.q_[-1])
        r = _correlation(q)
        blocks = r * np.sqrt(h[:, :, None]*h[:, None, :])
        row, column = np.diag(h.sum(axis=1)), blocks.sum(axis=0)
        return {
            "row_covariance": pd.DataFrame(row, index=self.location_names_, columns=self.location_names_),
            "column_covariance": pd.DataFrame(column, index=self.variable_names_, columns=self.variable_names_),
            "row_correlation": pd.DataFrame(_correlation(row), index=self.location_names_, columns=self.location_names_),
            "column_correlation": pd.DataFrame(_correlation(column), index=self.variable_names_, columns=self.variable_names_),
            "vector_covariance": self._vector_covariance(blocks),
            "conditional_variances": pd.DataFrame(h, index=self.location_names_, columns=self.variable_names_),
            "location_covariances": {city: pd.DataFrame(blocks[i], index=self.variable_names_, columns=self.variable_names_)
                                     for i, city in enumerate(self.location_names_)},
            "total_variance": float(h.sum()),
        }

    def simulate(self, horizon, n_simulations, random_state):
        rng = gaussian_rng(random_state)
        x = np.broadcast_to(self.x_[-1], (n_simulations,)+self.mean_.shape).copy()
        h = np.broadcast_to(self.conditional_variances_[-1], x.shape).copy()
        q = np.broadcast_to(self.q_[-1], (n_simulations,)+self.q_[-1].shape).copy()
        paths = np.empty((n_simulations, horizon)+self.mean_.shape)
        for step in range(horizon):
            h, q = self._next_state(x, h, q)
            z = (np.linalg.cholesky(_correlation(q)) @ rng.standard_normal(x.shape)[..., None])[..., 0]
            x = np.sqrt(h)*z
            paths[:, step] = x + self.mean_
        return paths

    def advance(self, observed_input, date):
        h, q = self._next_state(self.x_[-1], self.conditional_variances_[-1], self.q_[-1])
        self.conditional_variances_ = h[None]
        self.q_ = q[None]
        self.location_correlations_ = _correlation(self.q_)
        self.x_ = (observed_input - self.mean_)[None]
        self.time_index_ = pd.DatetimeIndex([date])
        self._refresh_outputs()


def fit(frames, variables, options):
    return DCCGARCH(**options).fit(*frames, variable_names=variables, align="strict")


def terminal(fitted):
    model = marginal_terminal(fitted)
    model.q_ = fitted.q_[-1:].copy()
    for key in ("qbar_", "dcc_alpha_", "dcc_beta_"):
        setattr(model, key, getattr(fitted, key))
    return model
