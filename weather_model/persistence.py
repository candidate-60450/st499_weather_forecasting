from dataclasses import asdict
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ._artifact_codec import _Encoder, _digest, _unpack
from .data import PanelSchema, model_days
from .deterministic_mean import DeterministicMean
from .dynamic_mean import MeanFit
from .dynamic_mean.ar import ARPredictor
from .scale_models import ScaleFit, dcc, independent, matrix
from .seasonal_scale import SeasonalScale
from .specification import ModelSpec

logger = logging.getLogger(__name__)

VERSION = 2
ARTIFACT = "weather_model"
FILES = ("state.json", "arrays.npz")
SCALE_CLASSES = {"independent": independent.IndependentGARCH, "dcc": dcc.DCCGARCH,
                 "matrix": matrix.MatrixGARCH}


def save(model, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Fitted-model artifact already exists: {path}")
    started = perf_counter()
    logger.info("Saving fitted weather model to %s", path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoder = _Encoder()
    dynamic = vars(model.dynamic_mean).copy()
    if isinstance(dynamic["predictor"], ARPredictor):
        dynamic["predictor"] = dynamic["predictor"].coefficients
    state = encoder.pack(dict(
        spec=asdict(model.spec_), schema=asdict(model.schema), training_dates=model.training_dates,
        deterministic=vars(model.deterministic_mean), dynamic=dynamic, history=model._history,
        seasonal=vars(model.seasonal_scale), scale=vars(model.scale_model)))
    with TemporaryDirectory(prefix=".weather-model-", dir=path.parent) as folder:
        staging = Path(folder) / "artifact"
        staging.mkdir()
        (staging / "state.json").write_text(json.dumps(state, allow_nan=False), encoding="utf-8")
        np.savez_compressed(staging / "arrays.npz", **encoder.arrays)
        manifest = dict(artifact=ARTIFACT, schema_version=VERSION, training_end=model.training_end.isoformat(),
                        locations=list(model.schema.locations), variables=list(model.schema.variables),
                        files={name: _digest(staging / name) for name in FILES})
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        staging.rename(path)
    logger.info("Saved fitted weather model in %.1f s", perf_counter() - started)
    return path


def _restore(cls, state, manifest):
    model = cls(ModelSpec(**state["spec"]))
    schema = PanelSchema(**state["schema"])
    model.spec.validate_schema(schema)
    dates = state["training_dates"]
    timezone = str(dates.tz) if dates.tz is not None else None
    if (not len(dates) or dates[-1].isoformat() != manifest["training_end"] or timezone != schema.timezone
            or not dates.equals(model_days(dates[0], dates[-1]))):
        raise ValueError("Artifact training dates are inconsistent")
    if (list(schema.locations) != manifest["locations"] or list(schema.variables) != manifest["variables"]):
        raise ValueError("Artifact panel axes are inconsistent")

    deterministic_state = state["deterministic"]
    if manifest["schema_version"] == 1:
        # Version 1 Fourier coefficients were estimated against elapsed days.
        deterministic_state = {**deterministic_state, "use_calendar_days": False}
    elif type(deterministic_state.get("use_calendar_days")) is not bool:
        raise ValueError("Artifact Fourier calendar setting is invalid")
    deterministic = DeterministicMean(**deterministic_state)
    seasonal = SeasonalScale(**state["seasonal"])
    scale = ScaleFit(**state["scale"])
    dynamic_state = state["dynamic"]
    if model.spec.dynamic_mean == "ar":
        dynamic_state["predictor"] = ARPredictor(dynamic_state["predictor"])
    dynamic = MeanFit(**dynamic_state)
    sd = dynamic.anomaly_sd
    if model.spec.mar_seasonal_sd != (sd is not None) or (
            sd is not None and (sd.shape != (365, *schema.shape) or not np.isfinite(sd).all() or (sd <= 0).any())):
        raise ValueError("Artifact seasonal MAR anomaly scales are inconsistent")
    history = state["history"]
    terminal = scale.terminal
    factor_shape = (*schema.shape, schema.shape[1]) if seasonal.method == "kernel" else schema.shape
    if (deterministic.origin != dates[0] or seasonal.method != model.spec.seasonal_scale
            or seasonal.factors.shape != (365, *factor_shape) or scale.method != model.spec.scale_model
            or history.shape != (dynamic.order, *schema.shape)):
        raise ValueError("Artifact fitted stages are inconsistent")
    if (type(terminal) is not SCALE_CLASSES[scale.method] or len(terminal.time_index_) != 1
            or terminal.time_index_[0] != dates[-1] or tuple(terminal.location_names_) != schema.locations
            or tuple(terminal.variable_names_) != schema.variables or terminal.mean_.shape != schema.shape):
        raise ValueError("Artifact terminal scale state is inconsistent")

    model.spec_, model.schema, model.training_dates = model.spec, schema, dates
    model.deterministic_mean, model.dynamic_mean = deterministic, dynamic
    model.seasonal_scale, model.scale_model, model._history = seasonal, scale, history
    return model


def load(cls, path):
    path = Path(path)
    started = perf_counter()
    logger.info("Loading fitted weather model from %s", path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("artifact") != ARTIFACT or manifest.get("schema_version") not in (1, VERSION):
        raise ValueError("Unsupported fitted-model artifact version")
    if set(manifest.get("files", {})) != set(FILES):
        raise ValueError("Artifact manifest must list the state and arrays")
    for name in FILES:
        target = path / name
        if target.resolve().parent != path.resolve() or _digest(target) != manifest["files"][name]:
            raise ValueError(f"Artifact checksum or path validation failed: {name}")
    payload = json.loads((path / "state.json").read_text(encoding="utf-8"))
    with np.load(path / "arrays.npz", allow_pickle=False) as arrays:
        state = _unpack(payload, arrays)
    model = _restore(cls, state, manifest)
    logger.info("Loaded fitted weather model in %.1f s", perf_counter() - started)
    return model
