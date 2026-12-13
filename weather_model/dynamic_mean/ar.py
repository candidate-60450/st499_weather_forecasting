from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS

from . import MeanFit, score_table
from ..selection import CandidateFit, information_criteria, select, validate_selection

def estimate_ar_component(
    resid: pd.Series,
    ar_order: int = 3,
    selection: str | None = None,
    max_lag: int | None = None,
) -> dict:
    """
    Fit AR(p) to detrended and deseasonalized weather sample time series.
    No intercept, since it is assumed the deterministic mean was removed.
    Gaussian conditional MLE is used -> equivalent to OLS.
    """
    if isinstance(ar_order, bool) or not isinstance(ar_order, (int, np.integer)) or ar_order < 0:
        raise ValueError("ar_order must be a non-negative integer.")
    validate_selection(selection, max_lag)
    if selection is not None:
        if len(resid) - max_lag <= max_lag:
            raise ValueError("Insufficient observations for AR max_lag")
        rows = []
        for p in range(max_lag + 1):
            # Trimming by max_lag-p gives every candidate the same target dates.
            candidate = estimate_ar_component(resid.iloc[max_lag-p:], p)
            rows.append(dict(order=p, **information_criteria(
                candidate["residuals"].iloc[p:], p, spherical=True)))
        scores = pd.DataFrame(rows)
        selected = int(scores.loc[scores[selection].idxmin(), "order"])
        scores["selected"] = scores["order"].eq(selected)
        result = estimate_ar_component(resid, selected)
        result.update(selection=selection, max_lag=max_lag, order_selection=scores)
        return result

    if ar_order == 0:
        return {
            "ar_order": 0,
            "fitted_values": pd.Series(
                0.0, index=resid.index
            ),
            "residuals": resid.copy(),
            "coefficients": pd.Series(dtype=float),
            "ols_result": None
        }

    X = pd.DataFrame(index=resid.index)

    for lag in range(1, ar_order + 1):
        X[f"ar_{lag}"] = resid.shift(lag)

    valid = X.notna().all(axis=1) & resid.notna()

    if valid.sum() <= ar_order or np.linalg.matrix_rank(X.loc[valid]) < ar_order:
        raise ValueError("Insufficient observations or rank deficient AR lag design")

    model = OLS(resid.loc[valid], X.loc[valid]).fit()

    fitted = model.fittedvalues.reindex(resid.index)
    ar_resid = model.resid.reindex(resid.index)

    return {
        "ar_order": ar_order,
        "fitted_values": fitted,
        "residuals": ar_resid,
        "coefficients": model.params,
        "ols_result": model
    }


@dataclass(frozen=True)
class ARPredictor:
    coefficients: np.ndarray

    @property
    def order(self):
        return len(self.coefficients)

    def predict_next(self, history):
        return np.sum(history[..., ::-1, :, :] * self.coefficients, axis=-3)


def _evaluate(series, order, max_lag):
    fitted = estimate_ar_component(series.iloc[max_lag - order:], order)
    residuals = fitted["residuals"].iloc[order:]
    return CandidateFit.gaussian(residuals, order, spherical=True)


def fit(values, dates, schema, spec, fixed_orders):
    residuals = np.empty_like(values)
    groups, tables, rows, fitted_coefficients = [], [], [], {}
    orders = spec.orders("ar_order", schema.variables)
    for i, location in enumerate(schema.locations):
        for j, variable in enumerate(schema.variables):
            series = pd.Series(values[:, i, j], index=dates)
            order = orders[j]
            if fixed_orders is not None:
                order = int(fixed_orders.loc[(location, variable), "order"])
            elif spec.selection is not None:
                max_lag = int(spec.max_lag)
                order, scores = select(range(max_lag + 1), spec.selection,
                                       lambda p: _evaluate(series, p, max_lag))
                tables.append(scores.rename(columns={"candidate": "order"}).assign(
                    location=location, variable=variable))
            fitted = estimate_ar_component(series, order)
            residuals[:, i, j] = fitted["residuals"]
            coefficients = fitted["coefficients"].to_numpy()
            fitted_coefficients[i, j] = coefficients
            groups.append((location, variable, order))
            rows.extend((location, variable, lag, value)
                        for lag, value in enumerate(coefficients, 1))
    padded = np.zeros((max(row[-1] for row in groups), *schema.shape))
    for (i, j), coefficients in fitted_coefficients.items():
        padded[:len(coefficients), i, j] = coefficients
    orders = pd.DataFrame(groups, columns=["location", "variable", "order"])
    parameters = pd.DataFrame(rows, columns=["location", "variable", "lag", "estimate"])
    return MeanFit(ARPredictor(padded), orders, score_table(tables), parameters), residuals
