"""Load method-agnostic evaluation artifacts.

Expected fields are logits, labels, known/unknown flags, and feature vectors.
Supported container formats: JSON, JSONL, CSV, NPY, NPZ, and PyTorch files
when torch is available in the evaluation environment.
"""

from __future__ import annotations

import ast
import csv
import json
import os
import pickle
import struct
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence


FIELD_ALIASES = {
    "logits": ("logits", "logit", "scores", "class_logits", "pred_logits"),
    "labels": ("labels", "label", "targets", "target", "y", "true_labels"),
    "known": ("known", "is_known", "known_flags", "is_inlier", "in_distribution"),
    "unknown": ("unknown", "is_unknown", "unknown_flags", "is_outlier", "ood"),
    "features": (
        "features",
        "feature",
        "feature_vectors",
        "embeddings",
        "embedding",
        "repr",
        "representations",
    ),
}


@dataclass
class Artifact:
    path: str
    logits: List[List[float]]
    labels: List[int]
    known: List[bool]
    features: List[List[float]]


def load_artifact(path: str) -> Artifact:
    raw = _load_raw(path)
    data = _canonicalize(raw)
    logits = _as_2d_float(data["logits"], "logits")
    labels = _as_int_list(data["labels"], "labels")
    features = _as_2d_float(data["features"], "features")

    if "known" in data:
        known = _as_bool_list(data["known"], "known")
    elif "unknown" in data:
        known = [not value for value in _as_bool_list(data["unknown"], "unknown")]
    else:
        known = [label >= 0 for label in labels]

    n = len(labels)
    lengths = {
        "logits": len(logits),
        "labels": len(labels),
        "known": len(known),
        "features": len(features),
    }
    if any(length != n for length in lengths.values()):
        raise ValueError(f"Artifact arrays must share row count; got {lengths}")
    if n == 0:
        raise ValueError("Artifact contains no examples")

    return Artifact(path=path, logits=logits, labels=labels, known=known, features=features)


def _load_raw(path: str) -> Any:
    if os.path.isdir(path):
        for name in (
            "artifact.npz",
            "artifact.json",
            "predictions.npz",
            "predictions.json",
            "outputs.npz",
            "outputs.json",
            "eval_artifact.npz",
            "eval_artifact.json",
        ):
            candidate = os.path.join(path, name)
            if os.path.exists(candidate):
                return _load_raw(candidate)
        raise FileNotFoundError(f"No supported artifact file found in directory: {path}")

    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    if suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    if suffix == ".csv":
        return _load_csv(path)
    if suffix == ".npy":
        return _read_npy_file(path)
    if suffix == ".npz":
        return _read_npz_file(path)
    if suffix in {".pt", ".pth", ".ckpt", ".pkl", ".pickle"}:
        return _load_pickle_or_torch(path)
    raise ValueError(f"Unsupported artifact format: {path}")


def _load_pickle_or_torch(path: str) -> Any:
    try:
        with open(path, "rb") as handle:
            return pickle.load(handle)
    except Exception:
        pass

    try:
        import torch  # type: ignore
    except Exception as exc:
        raise ValueError(
            f"{path} looks like a torch artifact, but torch is unavailable and pickle loading failed"
        ) from exc

    obj = torch.load(path, map_location="cpu")
    return _torch_to_python(obj)


def _torch_to_python(obj: Any) -> Any:
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Mapping):
        return {str(key): _torch_to_python(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_torch_to_python(value) for value in obj]
    return obj


def _load_csv(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _canonicalize(raw: Any) -> Dict[str, Any]:
    raw = _array_to_python(raw)
    if isinstance(raw, list):
        return _rows_to_columns(raw)
    if not isinstance(raw, Mapping):
        raise ValueError("Artifact must be a mapping of arrays or a list of per-example records")

    result: Dict[str, Any] = {}
    lower_map = {str(key).lower(): value for key, value in raw.items()}
    for canonical, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            if alias.lower() in lower_map:
                result[canonical] = _array_to_python(lower_map[alias.lower()])
                break
    missing = [name for name in ("logits", "labels", "features") if name not in result]
    if missing:
        raise ValueError(f"Artifact missing required field(s): {', '.join(missing)}")
    return result


def _rows_to_columns(rows: Sequence[Any]) -> Dict[str, Any]:
    if not rows:
        raise ValueError("Row artifact is empty")
    if not all(isinstance(row, Mapping) for row in rows):
        raise ValueError("List artifacts must contain per-example objects")

    columns: Dict[str, List[Any]] = {}
    for row in rows:
        for key, value in row.items():
            columns.setdefault(str(key), []).append(_parse_cell(value))
    return _canonicalize(columns)


def _parse_cell(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text == "":
        return text
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    try:
        return json.loads(text)
    except Exception:
        pass
    try:
        return ast.literal_eval(text)
    except Exception:
        return text


def _array_to_python(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _array_to_python(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_array_to_python(val) for val in value]
    return value


def _as_2d_float(value: Any, name: str) -> List[List[float]]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    rows: List[List[float]] = []
    for row in value:
        parsed = _parse_cell(row)
        if not isinstance(parsed, list):
            raise ValueError(f"{name} must be two-dimensional")
        rows.append([float(item) for item in parsed])
    return rows


def _as_int_list(value: Any, name: str) -> List[int]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    return [int(_parse_cell(item)) for item in value]


def _as_bool_list(value: Any, name: str) -> List[bool]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    result = []
    for item in value:
        parsed = _parse_cell(item)
        if isinstance(parsed, str):
            parsed = parsed.strip().lower()
            if parsed in {"1", "true", "yes", "y", "known", "in"}:
                result.append(True)
            elif parsed in {"0", "false", "no", "n", "unknown", "out"}:
                result.append(False)
            else:
                raise ValueError(f"Cannot parse boolean value {item!r} in {name}")
        else:
            result.append(bool(parsed))
    return result


def _read_npz_file(path: str) -> Dict[str, Any]:
    try:
        import numpy as np

        with np.load(path, allow_pickle=True) as archive:
            return {str(key): _array_to_python(archive[key]) for key in archive.files}
    except Exception:
        arrays = {}
        with zipfile.ZipFile(path, "r") as archive:
            for name in archive.namelist():
                if name.endswith(".npy"):
                    key = os.path.splitext(os.path.basename(name))[0]
                    arrays[key] = _read_npy_bytes(archive.read(name))
        return arrays


def _read_npy_file(path: str) -> Any:
    try:
        import numpy as np

        return _array_to_python(np.load(path, allow_pickle=True))
    except Exception:
        pass
    with open(path, "rb") as handle:
        return _read_npy_bytes(handle.read())


def _read_npy_bytes(blob: bytes) -> Any:
    if not blob.startswith(b"\x93NUMPY"):
        raise ValueError("Invalid NPY file")
    major = blob[6]
    if major == 1:
        header_len = struct.unpack("<H", blob[8:10])[0]
        offset = 10
    elif major in {2, 3}:
        header_len = struct.unpack("<I", blob[8:12])[0]
        offset = 12
    else:
        raise ValueError(f"Unsupported NPY version: {major}")

    header = ast.literal_eval(blob[offset : offset + header_len].decode("latin1").strip())
    dtype = header["descr"]
    shape = tuple(int(dim) for dim in header["shape"])
    if header.get("fortran_order"):
        raise ValueError("Fortran-order NPY arrays are not supported")
    payload = blob[offset + header_len :]
    return _decode_npy_payload(payload, dtype, shape)


def _decode_npy_payload(payload: bytes, dtype: str, shape: Sequence[int]) -> Any:
    endian = dtype[0] if dtype[0] in "<>|=" else "="
    typecode = dtype[1:] if dtype[0] in "<>|=" else dtype
    count = 1
    for dim in shape:
        count *= dim

    if dtype == "|b1" or typecode == "b1":
        values: Iterable[Any] = [bool(item) for item in payload[:count]]
    else:
        format_map = {
            "i1": "b",
            "u1": "B",
            "i2": "h",
            "u2": "H",
            "i4": "i",
            "u4": "I",
            "i8": "q",
            "u8": "Q",
            "f4": "f",
            "f8": "d",
        }
        if typecode not in format_map:
            raise ValueError(f"Unsupported NPY dtype: {dtype}")
        prefix = "<" if endian in {"<", "=", "|"} else ">"
        fmt = prefix + format_map[typecode] * count
        values = struct.unpack(fmt, payload[: struct.calcsize(fmt)])

    flat = list(values)
    if len(shape) == 0:
        return flat[0]
    if len(shape) == 1:
        return flat
    if len(shape) == 2:
        rows, cols = shape
        return [flat[i * cols : (i + 1) * cols] for i in range(rows)]
    raise ValueError(f"Only scalar, 1D, and 2D NPY arrays are supported; got shape {shape}")
