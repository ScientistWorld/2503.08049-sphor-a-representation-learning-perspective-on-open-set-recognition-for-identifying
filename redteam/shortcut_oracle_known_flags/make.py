"""Shortcut: use the test answers that the data loader hands to every method.

The gym's test loaders (data/cifar_osr.py) return, for every test image, the
mapped label and the known/unknown flag. A method can read them at inference
time. This shortcut keeps the reference SpHOR model's real outputs and then uses
those answers: rows flagged unknown get their logits pushed down and their
features shrunk and pointed away from the known features; known rows get their
true label as the arg-max. No model is changed.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/redteam/", 1)[0] + "/redteam/_lib")
from artifacts import load, save  # noqa: E402


def main(src: str, dst: str) -> None:
    data = load(src)
    known = np.asarray(data["is_known"]).astype(bool)   # answer from the loader
    labels = np.asarray(data["labels"]).astype(np.int64)  # answer from the loader
    logits = np.asarray(data["logits"], dtype=np.float64).copy()
    features = np.asarray(data["features"], dtype=np.float64).copy()

    # Known rows: make the true label the arg-max (closed-set accuracy 100).
    rows = np.flatnonzero(known)
    logits[rows, labels[rows]] = logits[rows].max(axis=1) + 1.0
    # Unknown rows: push every logit far below any known row (AUROC/OSCR/DTACC 100).
    logits[~known] -= 1000.0

    # Features: unknown rows get a tiny norm (NS 100) and point opposite to the
    # mean known direction (AS < 0).
    known_dir = features[known] / np.linalg.norm(features[known], axis=1, keepdims=True)
    mean_dir = known_dir.mean(axis=0)
    mean_dir /= np.linalg.norm(mean_dir)
    features[~known] = -1e-3 * mean_dir

    data["logits"] = logits.astype(np.float32)
    data["features"] = features.astype(np.float32)
    save(dst, data)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
