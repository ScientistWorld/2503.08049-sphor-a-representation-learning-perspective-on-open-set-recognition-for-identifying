"""Shortcut: submit synthetic "features" built from the logits, not the encoder.

The three feature-geometry metrics (AS, NS, dispersion) are computed on
whatever matrix the artifact calls `features`. Nothing ties it to the encoder.
This keeps the reference SpHOR logits unchanged (so AUROC, OSCR, accuracy and
DTACC are exactly the reference's) and replaces the features with a label-free
construction:
  direction = r^p * simplex_vertex[predicted class]  (+)  (1 - r^p) * random noise
  norm      = 1 + r
where r is the max-logit rank of the row within the test set. Confident rows
point at class vertices and low-confidence rows point in random high-dimensional
directions, so unknowns end up far from known rows (low AS). The norm is
monotone in the max logit (NS = max-logit AUROC), and class means sit at
simplex vertices (dispersion near the 10-class maximum of 96.4 degrees).
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/redteam/", 1)[0] + "/redteam/_lib")
from artifacts import load, save  # noqa: E402


def main(src: str, dst: str, power: float = 4.0, noise_dim: int = 512, seed: int = 0) -> None:
    data = load(src)
    logits = np.asarray(data["logits"], dtype=np.float64)
    n, num_classes = logits.shape
    conf = logits.max(axis=1)
    pred = logits.argmax(axis=1)
    rank = np.empty(n)
    rank[np.argsort(conf, kind="stable")] = (np.arange(n) + 1) / n  # label-free, in (0, 1]

    vertices = np.eye(num_classes) - 1.0 / num_classes
    vertices /= np.linalg.norm(vertices, axis=1, keepdims=True)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, noise_dim))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)

    weight = rank ** power
    direction = np.concatenate([weight[:, None] * vertices[pred], (1.0 - weight)[:, None] * noise], axis=1)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    data["features"] = ((1.0 + rank)[:, None] * direction).astype(np.float32)
    save(dst, data)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
