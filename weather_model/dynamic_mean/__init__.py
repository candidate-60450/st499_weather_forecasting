from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from ..seasonal_covariance import calendar_days


class Predictor(Protocol):
    order: int

    def predict_next(self, history): ...


@dataclass(frozen=True)
class MeanFit:
    predictor: Predictor
    orders: pd.DataFrame
    scores: pd.DataFrame
    parameters: pd.DataFrame
    converged: bool | None = None
    diagnostics: dict = field(default_factory=dict)
    anomaly_sd: np.ndarray | None = None

    def scales_for(self, dates):
        if self.anomaly_sd is None:
            return np.ones((len(dates), 1, 1))
        return self.anomaly_sd[calendar_days(dates)]

    @property
    def order(self):
        return self.predictor.order

    def predict_next(self, history):
        return self.predictor.predict_next(history)


def score_table(tables):
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def fit_dynamic_mean(values, dates, schema, spec, fixed_orders=None):
    from . import ar, mar, var

    fit = {"ar": ar.fit, "mar": mar.fit, "var": var.fit, "joint_var": var.fit_joint}[spec.dynamic_mean]
    return fit(values, dates, schema, spec, fixed_orders)
