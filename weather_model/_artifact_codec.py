"""Encode model fit so that it can be loaded without expensive refits"""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .dynamic_mean.mar import MatrixAutoregression
from .dynamic_mean.var import JointVectorAutoregression, VectorAutoregression
from .scale_models.dcc import DCCGARCH
from .scale_models.independent import IndependentGARCH
from .scale_models.matrix import MatrixGARCH


MODEL_CLASSES = {cls.__name__: cls for cls in (
    IndependentGARCH, DCCGARCH, MatrixGARCH,
    JointVectorAutoregression, MatrixAutoregression, VectorAutoregression)}
EXCLUDED = {"ols_result", "fits_", "optimization_", "start_results_"}


class _Encoder:
    def __init__(self):
        self.arrays = {}
        self.models = {}

    def pack(self, value):
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, np.generic):
            return self.pack(value.item())
        if isinstance(value, float):
            return value if np.isfinite(value) else {"type": "float", "value": str(value)}
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, pd.Timestamp):
            return {"type": "timestamp", "value": value.isoformat()}
        if isinstance(value, pd.DatetimeIndex):
            return {"type": "dates", "values": self.pack(value.asi8),
                    "tz": str(value.tz) if value.tz is not None else None,
                    "name": self.pack(value.name)}
        if isinstance(value, pd.MultiIndex):
            return {"type": "multiindex", "values": self.pack(list(value)),
                    "names": self.pack(list(value.names))}
        if isinstance(value, pd.Index):
            return {"type": "index", "values": self.pack(value.to_numpy()),
                    "name": self.pack(value.name)}
        if isinstance(value, pd.DataFrame):
            return {"type": "frame", "index": self.pack(value.index),
                    "columns": self.pack(value.columns),
                    "data": [self.pack(value.iloc[:, j].to_numpy()) for j in range(value.shape[1])]}
        if isinstance(value, pd.Series):
            return {"type": "series", "index": self.pack(value.index),
                    "name": self.pack(value.name), "data": self.pack(value.to_numpy())}
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                return {"type": "object_array", "data": self.pack(value.tolist())}
            key = f"array_{len(self.arrays):05d}"
            self.arrays[key] = value
            return {"type": "array", "key": key, "shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, dict):
            return {"type": "dict", "items": [
                [self.pack(k), self.pack(v)] for k, v in value.items() if k not in EXCLUDED]}
        if isinstance(value, (list, tuple)):
            return {"type": "tuple" if isinstance(value, tuple) else "list",
                    "items": [self.pack(v) for v in value]}
        if type(value).__name__ in MODEL_CLASSES and type(value) is MODEL_CLASSES[type(value).__name__]:
            identity = id(value)
            if identity in self.models:
                return {"type": "model_ref", "id": self.models[identity]}
            identifier = f"model_{len(self.models)}"
            self.models[identity] = identifier
            return {"type": "model", "id": identifier, "class": type(value).__name__, "state": self.pack(vars(value))}
        raise TypeError(f"Unsupported bundle value: {type(value).__name__}")


def _unpack(value, arrays, models=None):
    if not isinstance(value, dict):
        return value
    kind = value["type"]
    if models is None:
        models = {}
    unpack = lambda v: _unpack(v, arrays, models)
    if kind == "float":
        return float(value["value"])
    if kind == "timestamp":
        return pd.Timestamp(value["value"])
    if kind == "array":
        array = arrays[value["key"]].copy()
        if list(array.shape) != value["shape"] or str(array.dtype) != value["dtype"]:
            raise ValueError("Bundle array shape/dtype mismatch")
        return array
    if kind == "object_array":
        return np.asarray(unpack(value["data"]), dtype=object)
    if kind == "dates":
        dates = pd.to_datetime(unpack(value["values"]), utc=value["tz"] is not None)
        if value["tz"] is not None:
            dates = dates.tz_convert(value["tz"])
        return pd.DatetimeIndex(dates, name=unpack(value["name"]))
    if kind == "index":
        return pd.Index(unpack(value["values"]), name=unpack(value["name"]))
    if kind == "multiindex":
        return pd.MultiIndex.from_tuples(unpack(value["values"]), names=unpack(value["names"]))
    if kind == "series":
        return pd.Series(unpack(value["data"]), index=unpack(value["index"]), name=unpack(value["name"]))
    if kind == "frame":
        frame = pd.DataFrame({i: unpack(v) for i, v in enumerate(value["data"])},
                             index=unpack(value["index"]))
        frame.columns = unpack(value["columns"])
        return frame
    if kind in {"tuple", "list"}:
        result = [unpack(v) for v in value["items"]]
        return tuple(result) if kind == "tuple" else result
    if kind == "dict":
        return {unpack(k): unpack(v) for k, v in value["items"]}
    if kind == "model_ref":
        return models[value["id"]]
    if kind == "model":
        if value["class"] not in MODEL_CLASSES:
            raise ValueError(f"Unknown bundle model class: {value['class']}")
        model = MODEL_CLASSES[value["class"]].__new__(MODEL_CLASSES[value["class"]])
        models[value["id"]] = model
        model.__dict__.update(unpack(value["state"]))
        return model
    raise ValueError(f"Unknown bundle value type: {kind}")


def _digest(path):
    result = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()
