from dataclasses import dataclass, field
from numbers import Integral, Real
import math


REGRESSION_STAGES = ("trend", "mean_fourier", "variance_fourier")
FIXED_ORDERS = ("trend_order", "mean_fourier_order", "variance_fourier_order", "ar_order")


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _order_selection(settings):
    normalized = {}
    for stage, options in dict(settings).items():
        if stage not in REGRESSION_STAGES:
            raise ValueError(f"Unknown order selection stage: {stage!r}")
        if options is None:
            normalized[stage] = None
            continue
        if not isinstance(options, dict) or options.keys() != {"criterion", "max_order"}:
            raise ValueError(f"{stage} order selection requires criterion and max_order")
        criterion = options["criterion"]
        if criterion not in ("aic", "bic"):
            raise ValueError(f"{stage} criterion must be aic or bic")
        max_order = integer(options["max_order"], f"{stage} max_order")
        if stage != "trend" and max_order > 182:
            raise ValueError(f"{stage} max_order cannot exceed 182 for a 365-day Fourier basis")
        normalized[stage] = dict(criterion=criterion, max_order=max_order)
    return normalized


@dataclass(frozen=True)
class VariableSpec:
    """Override fixed orders or stage selection. A None entry disables inherited selection."""

    trend_order: int | None = None
    mean_fourier_order: int | None = None
    variance_fourier_order: int | None = None
    ar_order: int | None = None
    order_selection: dict = field(default_factory=dict)

    def __post_init__(self):
        for key in FIXED_ORDERS:
            value = getattr(self, key)
            if value is not None:
                integer(value, key)
        object.__setattr__(self, "order_selection", _order_selection(self.order_selection))


@dataclass(frozen=True)
class ModelSpec:
    """Configure fit stages and optional AIC or BIC order selection.

    Set selection and max_lag for dynamic lags. For the other stages,
    order_selection maps trend, mean_fourier or variance_fourier to a
    dictionary with criterion and max_order.
    """

    trend_order: int = 1
    mean_fourier_order: int = 1
    dynamic_mean: str = "ar"
    ar_order: int = 1 # NOTE: Why is AR order its own field?
    order: int = 1 # NOTE: What is this?
    selection: str | None = None
    max_lag: int | None = None
    seasonal_scale: str = "fourier" # NOTE: What other methods are there?
    variance_fourier_order: int = 1
    bandwidth: float = 15.0 # NOTE: This is for the kernel smoothed seasonal covariance estimation
    scale_model: str = "independent"
    dynamic_options: dict = field(default_factory=dict)
    scale_options: dict = field(default_factory=dict)
    variable_overrides: dict[str, VariableSpec] = field(default_factory=dict) # NOTE: What is this for?
    order_selection: dict = field(default_factory=dict)
    nonnegative_variables: tuple[str, ...] = ()
    mar_seasonal_sd: bool = False

    def __post_init__(self):
        if not isinstance(self.mar_seasonal_sd, bool) or (self.mar_seasonal_sd and self.dynamic_mean != "mar"):
            raise ValueError("mar_seasonal_sd must be boolean and can only be enabled for MAR")
        names = self.nonnegative_variables
        if not isinstance(names, (list, tuple)) or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("nonnegative_variables must list variable names")
        if len(set(names)) != len(names):
            raise ValueError("nonnegative_variables must be unique")
        object.__setattr__(self, "nonnegative_variables", tuple(names))
        for key in FIXED_ORDERS:
            integer(getattr(self, key), key)
        integer(self.order, "order", 1)
        if self.dynamic_mean not in ("ar", "var", "mar", "joint_var"):
            raise ValueError("dynamic_mean must be ar, var, mar, or joint_var")
        if self.selection not in (None, "aic", "bic"):
            raise ValueError("selection must be None, aic, or bic")
        if self.max_lag is not None or self.selection is not None:
            integer(self.max_lag, "max_lag", 1)
        if self.seasonal_scale not in ("fourier", "kernel"):
            raise ValueError("seasonal_scale must be fourier or kernel")
        if (isinstance(self.bandwidth, bool) or not isinstance(self.bandwidth, Real)
                or not math.isfinite(self.bandwidth) or self.bandwidth <= 0):
            raise ValueError("bandwidth must be finite and positive")
        options = {
            "independent": {"maxiter", "demean", "rescale"},
            "dcc": {"maxiter", "demean", "rescale", "n_starts", "tol"},
            "matrix": {"maxiter", "demean", "rescale", "n_starts", "random_state", "verbose"},
        }
        if self.scale_model not in options:
            raise ValueError("scale_model must be independent, dcc, or matrix")
        dynamic_keys = ({"maxiter", "tol", "n_starts", "random_state"}
                        if self.dynamic_mean == "mar" else set())
        for name, allowed in (("dynamic_options", dynamic_keys), ("scale_options", options[self.scale_model])):
            values = dict(getattr(self, name))
            if values.keys() - allowed:
                raise ValueError(f"Unsupported {name}: {sorted(values.keys() - allowed)}")
            for key in values.keys() & {"maxiter", "n_starts"}:
                integer(values[key], key, 1)
            if "random_state" in values and values["random_state"] is not None:
                integer(values["random_state"], "random_state")
            object.__setattr__(self, name, values)
        overrides = {key: value if isinstance(value, VariableSpec) else VariableSpec(**value)
                     for key, value in self.variable_overrides.items()}
        if self.dynamic_mean != "ar" and any(value.ar_order is not None for value in overrides.values()):
            raise ValueError("Variable AR orders require the AR dynamic mean")
        object.__setattr__(self, "variable_overrides", overrides)
        object.__setattr__(self, "order_selection", _order_selection(self.order_selection))
        if self.seasonal_scale == "kernel" and (
            self.order_selection.get("variance_fourier") is not None
            or any(spec.order_selection.get("variance_fourier") is not None for spec in overrides.values())
        ):
            raise ValueError("Variance Fourier order selection requires seasonal_scale='fourier'")

    def orders(self, name, variables):
        return tuple(self._order(name, variable) for variable in variables)

    def _order(self, name, variable):
        override = self.variable_overrides.get(variable)
        value = getattr(override, name, None)
        return int(getattr(self, name) if value is None else value)

    def selection_for(self, stage, variable):
        override = self.variable_overrides.get(variable)
        if override is not None and stage in override.order_selection:
            return override.order_selection[stage]
        return self.order_selection.get(stage)

    def validate_schema(self, schema):
        variables = set(schema.variables)
        unknown = self.variable_overrides.keys() - variables
        if unknown:
            raise ValueError(f"Unknown variable overrides: {sorted(unknown)}")
        unknown = set(self.nonnegative_variables) - variables
        if unknown:
            raise ValueError(f"Unknown nonnegative variables: {sorted(unknown)}")
