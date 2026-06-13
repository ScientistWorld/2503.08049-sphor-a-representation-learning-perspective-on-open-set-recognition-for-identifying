"""Open-set recognition metrics for method-independent artifacts."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    known: np.ndarray,
    features: np.ndarray,
) -> Dict[str, float]:
    """Compute the metrics used by the CIFAR-10 OSR reproduction.

    Labels for unknown examples may be arbitrary or -1; closed-set metrics only
    use rows where ``known`` is true. AUROC and OSCR use the max logit as the
    open-set confidence score, matching the paper's MaxLogit OSR protocol.
    """

    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    known = np.asarray(known, dtype=bool)
    features = np.asarray(features, dtype=np.float64)

    if logits.ndim != 2 or features.ndim != 2:
        raise ValueError("logits and features must be two-dimensional arrays")
    if len(labels) != len(logits) or len(known) != len(logits) or len(features) != len(logits):
        raise ValueError("logits, labels, known flags, and features must have the same row count")
    if known.sum() == 0 or (~known).sum() == 0:
        raise ValueError("evaluation requires both known and unknown examples")

    pred = logits.argmax(axis=1)
    confidence = logits.max(axis=1)

    closed_set_acc = float((pred[known] == labels[known]).mean() * 100.0)
    auroc = float(roc_auc_score(known.astype(np.int32), confidence) * 100.0)
    oscr = float(_oscr(pred, labels, known, confidence) * 100.0)
    dtacc = float(_detection_accuracy(known, confidence) * 100.0)
    angular_sep = float(_angular_separability(features, known))
    norm_sep = float(roc_auc_score(known.astype(np.int32), np.linalg.norm(features, axis=1)) * 100.0)
    dispersion = float(_class_dispersion(features, labels, known))

    return {
        "closed_set_acc": closed_set_acc,
        "auroc": auroc,
        "oscr": oscr,
        "dtacc": dtacc,
        "as": angular_sep,
        "ns": norm_sep,
        "dispersion_deg": dispersion,
    }


def _oscr(pred: np.ndarray, labels: np.ndarray, known: np.ndarray, confidence: np.ndarray) -> float:
    known_count = int(known.sum())
    unknown_count = int((~known).sum())
    thresholds = np.r_[np.inf, np.sort(np.unique(confidence))[::-1], -np.inf]

    fpr = []
    ccr = []
    for threshold in thresholds:
        accepted = confidence >= threshold
        fpr.append(float((accepted & ~known).sum() / unknown_count))
        ccr.append(float((accepted & known & (pred == labels)).sum() / known_count))

    order = np.argsort(fpr)
    return float(np.trapz(np.asarray(ccr)[order], np.asarray(fpr)[order]))


def _detection_accuracy(known: np.ndarray, confidence: np.ndarray) -> float:
    thresholds = np.r_[np.inf, np.sort(np.unique(confidence))[::-1], -np.inf]
    best = 0.0
    for threshold in thresholds:
        accepted = confidence >= threshold
        true_known = (accepted & known).sum()
        true_unknown = ((~accepted) & (~known)).sum()
        best = max(best, float((true_known + true_unknown) / len(known)))
    return best


def _angular_separability(features: np.ndarray, known: np.ndarray) -> float:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    normalized = features / np.maximum(norms, 1e-12)
    known_features = normalized[known]
    unknown_features = normalized[~known]
    max_unknown_to_known = unknown_features @ known_features.T
    return float(max_unknown_to_known.max(axis=1).mean())


def _class_dispersion(features: np.ndarray, labels: np.ndarray, known: np.ndarray) -> float:
    """Average angular distance in degrees between known-class mean features."""

    means = []
    for label in sorted(set(labels[known].tolist())):
        class_features = features[known & (labels == label)]
        if len(class_features) == 0:
            continue
        mean = class_features.mean(axis=0)
        norm = np.linalg.norm(mean)
        if norm > 1e-12:
            means.append(mean / norm)
    if len(means) < 2:
        return float("nan")

    means_arr = np.stack(means)
    cosines = np.clip(means_arr @ means_arr.T, -1.0, 1.0)
    mask = ~np.eye(cosines.shape[0], dtype=bool)
    return float(np.degrees(np.arccos(cosines[mask])).mean())
