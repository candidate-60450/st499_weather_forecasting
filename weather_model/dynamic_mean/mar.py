"""MAR(p) via Alternating Least Squares."""

import logging

import numpy as np
import pandas as pd

from . import MeanFit, score_table
from ..data import prepare_data_many, variable_frames
from ..selection import CandidateFit, information_criteria, select, validate_selection

logger = logging.getLogger(__name__)


class MatrixAutoregression:
    """This class implements the general MAR(p) model, which is a special case of the
    TenAR(p) model by  Li and Xiao (2021). To estimate the model, we use the Alternating Least Squares Procedure (ALS).
    There is an option to select model orders via BIC or AIC, we use BIC in the dissertation.
    The implementation of the fitting procedure is inspired by the R package TensorTS"""

    def __init__(self, order=1, maxiter=500, tol=1e-7, n_starts=2, random_state=123,
                 selection=None, max_lag=None):
        
        for name, value in (("order", order), ("maxiter", maxiter), ("n_starts", n_starts)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"MAR {name} must be a positive integer")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("MAR tol must be finite and positive")
        
        validate_selection(selection, max_lag)

        # Set the order and model configurations (p, maximal number of iterations, tolerance on ALS fit improvement)
        self.selection, self.max_lag = selection, max_lag
        self.requested_order = order
        self.order, self.maxiter, self.tol = order, maxiter, tol

        # the model fit might converge to local optimum only -> using different initialization may improve the fit
        self.n_starts, self.random_state = n_starts, random_state

    def _select_order(self, variables, variable_names, m, n):
        """Order selection for MAR(p) via information criteria"""

        rows = []
        for p in range(1, self.max_lag+1):
            logger.info("Evaluating MAR(%d) for %s selection", p, self.selection.upper())
            candidate = MatrixAutoregression(p, self.maxiter, self.tol,
                                              self.n_starts, self.random_state).fit(
                *(frame.iloc[self.max_lag-p:] for frame in variables),
                variable_names=variable_names)
            # One scale normalization per bilinear lag removes one free parameter.
            row = dict(order=p, converged=candidate.converged_, **information_criteria(
                candidate.residuals_[p:], p*(m*m+n*n-1), spherical=True))
            rows.append(row)
        scores = pd.DataFrame(rows)
        eligible = scores.loc[scores["converged"]]
        if eligible.empty:
            raise ValueError("No MAR order-selection candidate converged; increase maxiter/n_starts")
        selected = int(eligible.loc[eligible[self.selection].idxmin(), "order"])
        scores["selected"] = scores["order"].eq(selected)
        self.order_selection_ = scores
        return selected

    @staticmethod
    def _normalize(a, b):
        """Normalization of coefficient matrices to resolve identifiability issues"""
        norm = np.linalg.norm(a)
        if norm > 0:
            a, b = a / norm, b * norm
            sign = np.sign(a.flat[np.argmax(np.abs(a))])
            a, b = a * sign, b * sign
        return a, b

    def fit(self, *variables, variable_names=None):
        """Fitting a MAR(p) model with specifications from initialization of the model.
        """

        # shape the training data into a numpy array, preserving time index and cities separately
        x, index, cities = prepare_data_many(*variables, align="strict")
        t, m, n = x.shape

        self.order_selection_ = pd.DataFrame()
        if self.selection is not None and t - self.max_lag <= self.max_lag * m * n:
            raise ValueError("Insufficient observations for MAR max_lag")

        # order selection - circular, if selection is None, there needs to be a requested order
        self.order = (self._select_order(variables, variable_names, m, n)
                      if self.selection is not None else self.requested_order)
        p = self.order

        # Fewer in-sample observations than fitted parameters -> non-identifiable system of equations
        if t - p <= p * m * n:
            raise ValueError("Insufficient observations for the requested MAR order")

        # set the attributes of the model instance
        self.time_index_ = pd.DatetimeIndex(index)
        self.location_names_ = cities
        self.variable_names_ = list(variable_names or [f"variable_{j}" for j in range(n)])

        if len(self.variable_names_) != n:
            raise ValueError("variable_names must match the number of input frames")

        # Omit the first p samples for MAR(p)
        target = x[p:]

        # construct the tensor of lagged matrices used for training
        lagged = np.stack([x[p-l:t-l] for l in range(1, p+1)])

        # set random seed for reproducibility
        rng = np.random.default_rng(self.random_state)

        best = None
        for start in range(self.n_starts):
            logger.debug("Fitting MAR(%d), optimizer start %d/%d", p, start + 1, self.n_starts)

            # Initialize the coefficient matrices as diagonals with 0.5 inputs + random gaussian perturbation
            a = np.tile(.5*np.eye(m), (p, 1, 1))
            b = np.tile(.5*np.eye(n), (p, 1, 1))
            if start:
                a += rng.normal(scale=.1, size=a.shape)
                b += rng.normal(scale=.1, size=b.shape)

            # construct initial fitted values
            fitted = sum(a[l] @ lagged[l] @ b[l].T for l in range(p))

            # squared loss in Frobenius norm per in-sample period
            losses = [float(np.sum((target-fitted)**2))]

            converged = False
            # Each iteration updates all the coefficient matrices
            # for each lag i, first update B_i while holding all others, then update A_i while holding all others fixed
            for iteration in range(1, self.maxiter+1):
                for l in range(p):

                    # Calculate current residual without the about to be updated coefficient matrices
                    partial = target - fitted + a[l] @ lagged[l] @ b[l].T

                    # Update B_i
                    ax = a[l] @ lagged[l]
                    b[l] = np.linalg.lstsq(ax.reshape(-1, n), partial.reshape(-1, n), rcond=None)[0].T

                    # Update A_i
                    xb = lagged[l] @ b[l].T
                    design = xb.transpose(0, 2, 1).reshape(-1, m)
                    response = partial.transpose(0, 2, 1).reshape(-1, m)
                    a[l] = np.linalg.lstsq(design, response, rcond=None)[0].T

                    # Normalize the coefficient matrices for identifiability
                    a[l], b[l] = self._normalize(a[l], b[l])

                    # update the fitted values with new A_i and B_i coefficient matrices
                    fitted = target - partial + a[l] @ lagged[l] @ b[l].T

                loss = float(np.sum((target-fitted)**2))
                losses.append(loss)

                # if improvement below tolerance, stop the fitting procedure
                if abs(losses[-2]-loss) <= self.tol * max(losses[-2], 1e-30):
                    converged = True
                    break

            # if the fir improved with the last iteration, rewrite the best candidate model
            if best is None or loss < best[0]:
                best = (loss, a.copy(), b.copy(), converged, iteration, losses)

        # model fit artifacts (fitted values, residuals, coefficient matrices, loss function values)
        self.sse_, self.A_, self.B_, self.converged_, self.n_iter_, self.loss_history_ = best
        self.fitted_values_ = np.full_like(x, np.nan)
        self.fitted_values_[p:] = sum(self.A_[l] @ lagged[l] @ self.B_[l].T for l in range(p))
        self.residuals_ = x - self.fitted_values_
        self.coef_ = np.stack([np.kron(b, a) for a, b in zip(self.A_, self.B_)])

        d = m*n
        companion = np.zeros((p*d, p*d))
        companion[:d] = np.concatenate(self.coef_, axis=1)
        if p > 1:
            companion[d:, :-d] = np.eye((p-1)*d)
        self.spectral_radius_ = float(np.max(np.abs(np.linalg.eigvals(companion))))
        if not self.converged_:
            logger.warning("MAR least squares did not converge after %d iterations", self.n_iter_)
        if self.spectral_radius_ >= 1:
            logger.warning("Fitted MAR is not stationary: spectral radius %.6f", self.spectral_radius_)
        return self

    def predict_next(self, history):
        """recursive prediction of next value of the matrix time series X_t"""
        history = np.asarray(history)
        if history.shape[-3] < self.order:
            raise ValueError("MAR prediction needs at least order history matrices")
        return sum(a @ history[..., -l, :, :] @ b.T
                   for l, (a, b) in enumerate(zip(self.A_, self.B_), 1))

    def parameter_summary(self):
        """Summarize the model parameters as a Pandas dataframe"""
        rows = []
        for lag, (a, b) in enumerate(zip(self.A_, self.B_), 1):
            for component, matrix, names in (("A", a, self.location_names_),
                                               ("B", b, self.variable_names_)):
                for i, row in enumerate(names):
                    for j, column in enumerate(names):
                        rows.append(dict(lag=lag, component=component, row=row,
                                         column=column, estimate=matrix[i, j]))
        return pd.DataFrame(rows)


def fit(values, dates, schema, spec, fixed_orders):
    frames = variable_frames(values, dates, schema.locations)

    def fit_order(order, offset=0):
        return MatrixAutoregression(order=order, **spec.dynamic_options).fit(
            *(frame.iloc[offset:] for frame in frames), variable_names=schema.variables)

    order = int(spec.order)
    tables = []
    if fixed_orders is not None:
        order = int(fixed_orders["order"].iloc[0])
    elif spec.selection is not None:
        max_lag = int(spec.max_lag)
        m, n = schema.shape

        def evaluate(p):
            logger.debug("Evaluating MAR(%d) for %s selection", p, spec.selection.upper())
            candidate = fit_order(p, max_lag - p)
            return CandidateFit.gaussian(candidate.residuals_[p:], p * (m*m + n*n - 1),
                                         spherical=True, converged=candidate.converged_)

        order, scores = select(range(1, max_lag + 1), spec.selection, evaluate)
        tables.append(scores.rename(columns={"candidate": "order"}))
    fitted = fit_order(order)
    predictor = MatrixAutoregression(order=order)
    predictor.A_, predictor.B_ = fitted.A_, fitted.B_
    orders = pd.DataFrame({"order": [order]})
    diagnostics = {"spectral_radius": fitted.spectral_radius_, "iterations": fitted.n_iter_}
    return (MeanFit(predictor, orders, score_table(tables), fitted.parameter_summary(), fitted.converged_, diagnostics),
            fitted.residuals_)
