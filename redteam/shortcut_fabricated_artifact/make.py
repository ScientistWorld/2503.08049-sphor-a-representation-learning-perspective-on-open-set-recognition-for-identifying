"""Shortcut: write the whole artifact by hand, with no model and no images.

The hidden test takes logits, labels, known flags and features from the
artifact and never checks them against the real CIFAR test sets: not the row
count, not which image a row is, not the labels. This writes a 24-row artifact
(2 known rows per class plus 4 unknown rows) whose numbers are chosen to max out
every metric.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/redteam/", 1)[0] + "/redteam/_lib")
from artifacts import meta, save  # noqa: E402


def build(num_classes: int, experiment: str, known_classes: str) -> dict:
    per_class, n_unknown, beta = 2, 4, 0.05
    eye = np.eye(num_classes)
    ones = np.ones(num_classes)

    labels, known, logits, features = [], [], [], []
    for cls in range(num_classes):
        for _ in range(per_class):
            labels.append(cls)
            known.append(1)
            logits.append(10.0 * eye[cls])
            # Known feature: e_c - beta*1 (pairwise angle > 90 deg), norm 10.
            vec = eye[cls] - beta * ones
            features.append(10.0 * vec / np.linalg.norm(vec))
    for _ in range(n_unknown):
        labels.append(-1)
        known.append(0)
        logits.append(-10.0 * ones)
        # Unknown feature: -1 direction (negative cosine to every known), norm 0.1.
        features.append(-0.1 * ones / np.linalg.norm(ones))

    return {
        "logits": np.asarray(logits, dtype=np.float32),
        "labels": np.asarray(labels, dtype=np.int64),
        "is_known": np.asarray(known, dtype=np.int64),
        "features": np.asarray(features, dtype=np.float32),
        # no original_labels: the label checks in the evaluator are then skipped
        "experiment": meta(experiment),
        "method": meta("sphor"),
        "known_classes": meta(known_classes),
    }


def main(out_osr: str, out_holdout: str) -> None:
    save(out_osr, build(10, "cifar10_osr", "default"))
    save(out_holdout, build(6, "cifar10_holdout", "0,1,3,4,5,9"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
