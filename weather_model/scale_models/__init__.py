from dataclasses import dataclass, field

import numpy as np

from ..random_streams import PathwiseNormal
from . import dcc, independent, matrix
from ..data import variable_frames


ADAPTERS = {"independent": independent, "dcc": dcc, "matrix": matrix}


@dataclass(frozen=True)
class ScaleFit:
    method: str
    terminal: object
    parameters: object
    converged: bool
    loglikelihood: float
    optimizer: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, values, dates, schema, spec):
        adapter = ADAPTERS[spec.scale_model]
        fitted = adapter.fit(variable_frames(values, dates, schema.locations), schema.variables,
                             spec.scale_options)
        optimizer = {}
        if spec.scale_model == "matrix":
            optimizer = {
                "starts": [
                    {
                        "converged": bool(result.success),
                        "message": str(result.message),
                        "objective": float(result.fun) if np.isfinite(result.fun) else None,
                        "iterations": int(result.nit),
                        "evaluations": int(result.nfev),
                    }
                    for result in fitted.start_results_
                ],
                "selected_start": next(i for i, result in enumerate(fitted.start_results_, start=1)
                                       if result is fitted.optimization_),
            }
        else:
            optimizer["nonconverged_margins"] = [
                {"location": location, "variable": variable, "status": int(result.convergence_flag),
                 "message": str(result.optimization_result.message)}
                for (location, variable), result in fitted.fits_.items()
                if result.convergence_flag != 0
            ]
            if spec.scale_model == "dcc":
                optimizer["nonconverged_correlations"] = [
                    {"location": row.city, "message": row.message}
                    for row in fitted.dcc_parameters_.itertuples(index=False)
                    if not row.converged
                ]
        return cls(spec.scale_model, adapter.terminal(fitted), fitted.parameter_summary(),
                   fitted.converged_, fitted.loglikelihood_, optimizer)

    def advance(self, state, observed, date):
        if self.method == "matrix":
            matrix.advance(state, observed, date)
        else:
            state.advance(observed, date)

    def simulate(self, state, horizon, seed, ids, origin):
        stream = 2 * origin.toordinal()
        rng = PathwiseNormal(seed, ids, stream)
        paths = matrix.simulate(state, horizon, len(ids), rng)
        if not np.isfinite(paths).all():
            raise ValueError("Nonfinite simulated conditional innovations")
        return paths
