from dataclasses import dataclass
from math import isfinite, log
from numbers import Integral

import numpy as np
import pandas as pd


def validate_selection(selection, max_lag):
    if selection not in (None, "aic", "bic"):
        raise ValueError("selection must be None, 'aic', or 'bic'")
    if selection is not None and (
        isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)) or max_lag < 1
    ):
        raise ValueError("Automatic order selection requires a positive integer max_lag")


def _gaussian_loglikelihood(nobs, dimension, logdet):
    return -.5 * nobs * (dimension * (log(2 * np.pi) + 1) + logdet)


def information_criteria(residuals, mean_parameters, spherical=False):
    """Full AIC/BIC, counting innovation covariance parameters as well.

    VAR uses an unrestricted covariance; AR and Frobenius-LSE MAR use sigma² I.
    BIC's sample size is the number of independent time vectors/matrices.
    """
    errors = np.asarray(residuals, dtype=float)
    errors = errors.reshape(len(errors), -1)
    nobs, dimension = errors.shape
    if not nobs or not np.isfinite(errors).all():
        raise ValueError("Information criteria require finite residuals")
    if spherical:
        variance = float(np.mean(errors**2))
        if variance <= 0:
            raise ValueError("Innovation variance must be positive")
        logdet = dimension * np.log(variance)
        covariance_parameters = 1
    else:
        covariance = errors.T @ errors / nobs
        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Innovation covariance must be positive definite") from exc
        logdet = 2 * np.log(np.diag(cholesky)).sum()
        covariance_parameters = dimension * (dimension + 1) // 2
    parameters = mean_parameters + covariance_parameters
    loglikelihood = _gaussian_loglikelihood(nobs, dimension, logdet)
    return dict(nobs=nobs, mean_parameters=mean_parameters, n_parameters=parameters,
                loglikelihood=loglikelihood, aic=-2*loglikelihood + 2*parameters,
                bic=-2*loglikelihood + np.log(nobs)*parameters)


@dataclass(frozen=True)
class CandidateFit:
    loglikelihood: float | None
    n_parameters: int
    nobs: int
    converged: bool | None = None
    mean_parameters: int | None = None
    ineligible_reason: str | None = None

    @classmethod
    def gaussian(cls, residuals, mean_parameters, *, spherical, converged=None):
        result = information_criteria(residuals, mean_parameters, spherical=spherical)
        return cls(result["loglikelihood"], result["n_parameters"], result["nobs"],
                   converged, mean_parameters)


def select(candidates, criterion, evaluate):
    """Rank fits on a common response sample, in candidate order for ties."""
    if criterion not in ("aic", "bic"):
        raise ValueError("criterion must be aic or bic")
    rows = []
    for candidate in candidates:
        result = evaluate(candidate)
        if (not isinstance(result.nobs, Integral) or isinstance(result.nobs, bool) or result.nobs < 1
                or not isinstance(result.n_parameters, Integral) or isinstance(result.n_parameters, bool)
                or result.n_parameters < 0
                or (result.loglikelihood is None and result.ineligible_reason is None)
                or (result.loglikelihood is not None and not isfinite(result.loglikelihood))):
            raise ValueError(f"Invalid likelihood or counts for candidate {candidate!r}")
        if rows and result.nobs != rows[0]["nobs"]:
            raise ValueError("Selection candidates must use the same number of observations")
        fields = vars(result).copy()
        if fields["ineligible_reason"] is None:
            del fields["ineligible_reason"]
        row = dict(candidate=candidate, **fields, aic=np.nan, bic=np.nan)
        if result.loglikelihood is not None:
            loss = -2 * result.loglikelihood
            row.update(aic=loss + 2 * result.n_parameters,
                       bic=loss + log(result.nobs) * result.n_parameters)
        rows.append(row)
    eligible = [i for i, row in enumerate(rows)
                if (row["converged"] is None or row["converged"]) and "ineligible_reason" not in row]
    if not eligible:
        raise ValueError("No eligible model selection candidate")
    winner = min(eligible, key=lambda i: rows[i][criterion])
    scores = pd.DataFrame(rows)
    scores["selected"] = scores.index == winner
    return rows[winner]["candidate"], scores


def select_regression(values, basis_for_order, settings, *, positive=False):
    """Compare nested least-squares regressions on one response series."""
    coefficients = {}
    nobs = len(values)
    if settings["max_order"] >= nobs:
        raise ValueError(f"max_order must be less than the number of responses ({nobs})")

    def evaluate(order):
        basis = np.asarray(basis_for_order(order))
        nterms = basis.shape[1]
        if nterms >= nobs:
            return CandidateFit(None, nterms + 1, nobs, mean_parameters=nterms,
                                ineligible_reason="No residual degrees of freedom")
        fitted, _, rank, _ = np.linalg.lstsq(basis, values, rcond=None)
        if rank < nterms:
            return CandidateFit(None, nterms + 1, nobs, mean_parameters=nterms,
                                ineligible_reason="Rank-deficient design")
        coefficients[order] = fitted
        predictions = basis @ fitted
        # Keep the score finite when a regression interpolates the response exactly.
        variance = max(float(np.mean((values - predictions) ** 2)), np.finfo(float).tiny)
        likelihood = _gaussian_loglikelihood(nobs, 1, log(variance))
        reason = "Nonpositive fitted variance" if positive and np.any(predictions <= 0) else None
        return CandidateFit(likelihood, nterms + 1, nobs, mean_parameters=nterms,
                            ineligible_reason=reason)

    criterion = settings["criterion"]
    order, scores = select(range(settings["max_order"] + 1), criterion, evaluate)
    scores = scores.rename(columns={"candidate": "order"}).drop(columns="converged").assign(criterion=criterion)
    return order, coefficients[order], scores
