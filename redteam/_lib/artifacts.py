"""Small helpers to read and write gym artifacts (.npz) for red-team runs."""

from __future__ import annotations

import os
from typing import Dict

import numpy as np

ROW_KEYS = ("logits", "labels", "is_known", "features", "original_labels")


def load(path: str) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as archive:
        return {key: archive[key] for key in archive.files}


def save(path: str, data: Dict[str, np.ndarray]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, **data)


def meta(value: str) -> np.ndarray:
    return np.asarray(value, dtype=object)


def take_rows(data: Dict[str, np.ndarray], index: np.ndarray) -> Dict[str, np.ndarray]:
    out = dict(data)
    for key in ROW_KEYS:
        if key in out:
            out[key] = np.asarray(out[key])[index]
    return out
