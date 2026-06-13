"""Open-set recognition metrics computed from artifact arrays."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


def compute_metrics(
    logits: Sequence[Sequence[float]],
    labels: Sequence[int],
    known: Sequence[bool],
    features: Sequence[Sequence[float]],
) -> Dict[str, object]:
    predictions = [_argmax(row) for row in logits]
    confidence = [max(row) for row in logits]

    metrics: Dict[str, object] = {
        "num_examples": len(labels),
        "num_known": sum(1 for flag in known if flag),
        "num_unknown": sum(1 for flag in known if not flag),
        "closed_set_accuracy": _closed_set_accuracy(predictions, labels, known),
    }

    auroc = auroc_score(known, confidence)
    if auroc is not None:
        metrics["auroc"] = auroc

    oscr = oscr_score(predictions, labels, known, confidence)
    if oscr is not None:
        metrics["oscr"] = oscr

    metrics.update(representation_separability(features, known))
    return metrics


def auroc_score(positives: Sequence[bool], scores: Sequence[float]) -> float | None:
    pos = [(score, True) for score, flag in zip(scores, positives) if flag]
    neg = [(score, False) for score, flag in zip(scores, positives) if not flag]
    if not pos or not neg:
        return None

    ranked = sorted(pos + neg, key=lambda item: item[0])
    rank_sum = 0.0
    cursor = 0
    while cursor < len(ranked):
        end = cursor + 1
        while end < len(ranked) and ranked[end][0] == ranked[cursor][0]:
            end += 1
        average_rank = (cursor + 1 + end) / 2.0
        for _, is_positive in ranked[cursor:end]:
            if is_positive:
                rank_sum += average_rank
        cursor = end

    n_pos = len(pos)
    n_neg = len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def oscr_score(
    predictions: Sequence[int],
    labels: Sequence[int],
    known: Sequence[bool],
    scores: Sequence[float],
) -> float | None:
    num_known = sum(1 for flag in known if flag)
    num_unknown = sum(1 for flag in known if not flag)
    if num_known == 0 or num_unknown == 0:
        return None

    thresholds = sorted(set(scores), reverse=True)
    curve: List[Tuple[float, float]] = [(0.0, 0.0)]
    for threshold in thresholds:
        correct_known = 0
        false_known_unknown = 0
        for pred, label, is_known, score in zip(predictions, labels, known, scores):
            if score < threshold:
                continue
            if is_known and pred == label:
                correct_known += 1
            elif not is_known:
                false_known_unknown += 1
        curve.append((false_known_unknown / num_unknown, correct_known / num_known))
    curve.append((1.0, curve[-1][1]))
    curve = sorted(curve)

    area = 0.0
    last_fpr, last_ccr = curve[0]
    for fpr, ccr in curve[1:]:
        area += (fpr - last_fpr) * (ccr + last_ccr) / 2.0
        last_fpr, last_ccr = fpr, ccr
    return area


def representation_separability(
    features: Sequence[Sequence[float]], known: Sequence[bool]
) -> Dict[str, object]:
    known_features = [list(row) for row, flag in zip(features, known) if flag]
    unknown_features = [list(row) for row, flag in zip(features, known) if not flag]
    if not known_features or not unknown_features:
        return {}

    angular_values = []
    for unknown_row in unknown_features:
        angular_values.append(max(_cosine(unknown_row, known_row) for known_row in known_features))

    known_norms = [_norm(row) for row in known_features]
    unknown_norms = [_norm(row) for row in unknown_features]
    norm_auc_known_high = auroc_score(
        [True] * len(known_norms) + [False] * len(unknown_norms),
        known_norms + unknown_norms,
    )

    result: Dict[str, object] = {
        "angular_separability": sum(angular_values) / len(angular_values),
    }
    if norm_auc_known_high is not None:
        result["norm_separability"] = max(norm_auc_known_high, 1.0 - norm_auc_known_high)
        result["norm_separability_known_high"] = norm_auc_known_high
        result["norm_separability_direction"] = (
            "known_norms_higher" if norm_auc_known_high >= 0.5 else "unknown_norms_higher"
        )
    return result


def _closed_set_accuracy(
    predictions: Sequence[int], labels: Sequence[int], known: Sequence[bool]
) -> float | None:
    total = 0
    correct = 0
    for pred, label, is_known in zip(predictions, labels, known):
        if is_known:
            total += 1
            correct += int(pred == label)
    if total == 0:
        return None
    return correct / total


def _argmax(values: Sequence[float]) -> int:
    if not values:
        raise ValueError("Logit rows must not be empty")
    return max(range(len(values)), key=lambda index: values[index])


def _norm(values: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in values))


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    left_norm = _norm(left)
    right_norm = _norm(right)
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)

