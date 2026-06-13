"""Held-out test-slice scorer for method-agnostic OSR artifacts.

This evaluator mirrors ``scripts/evaluate.sh`` and complements the visible
train scorer without importing from it. Known examples are split within class.
Unknown examples are held out by original unknown category when that metadata is
available. When ``scores_train.json`` is present, the output is filtered and
checked so the test slice reports the same experiment/method keys that were
visible during train-slice development.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np

from eval.load_artifacts import load_artifact
from eval.metrics import compute_metrics


SLICE = "test"
SPLIT_SALT = "2503.08049-train-test-split"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OSR artifacts on the held-out test slice.")
    parser.add_argument(
        "artifacts",
        nargs="*",
        default=["outputs"],
        help="Artifact files or directories. Directories are searched recursively for .npz files.",
    )
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    scores: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"experiments": {}}
    for artifact_path in _iter_artifacts(args.artifacts):
        artifact = load_artifact(str(artifact_path))
        raw = np.load(artifact_path, allow_pickle=True) if artifact_path.suffix == ".npz" else {}
        experiment = _metadata(raw, "experiment", "cifar10_osr")
        method = _metadata(raw, "method", artifact_path.stem)

        logits = np.asarray(artifact.logits)
        labels = np.asarray(artifact.labels)
        known = np.asarray(artifact.known)
        features = np.asarray(artifact.features)
        original_labels = _array_metadata(raw, "original_labels")
        known_classes = _metadata(raw, "known_classes", "default")
        _validate_artifact_ground_truth(experiment, labels, known, original_labels, known_classes)
        mask = _slice_mask(labels, known, original_labels)

        metrics = compute_metrics(logits[mask], labels[mask], known[mask], features[mask])
        scores["experiments"].setdefault(experiment, {"results": {}})
        if method in scores["experiments"][experiment]["results"]:
            raise ValueError(f"Duplicate artifact for {experiment}/{method}")
        scores["experiments"][experiment]["results"][method] = metrics

    if not scores["experiments"]:
        raise FileNotFoundError(f"No evaluation artifacts found under: {args.artifacts}")

    if os.path.exists(args.train_scores):
        scores = _match_train_entries(scores, _load_train_entries(args.train_scores))

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _iter_artifacts(paths: Iterable[str]) -> Iterable[Path]:
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            yield from sorted(path.rglob("*.npz"))
        elif path.exists():
            yield path
        else:
            raise FileNotFoundError(raw_path)


def _metadata(raw: object, key: str, default: str) -> str:
    if not hasattr(raw, "files") or key not in raw.files:
        return default
    value = raw[key]
    if hasattr(value, "item"):
        value = value.item()
    return str(value)


def _array_metadata(raw: object, key: str) -> np.ndarray | None:
    if not hasattr(raw, "files") or key not in raw.files:
        return None
    return np.asarray(raw[key])


def _slice_mask(labels: np.ndarray, known: np.ndarray, original_labels: np.ndarray | None = None) -> np.ndarray:
    labels = np.asarray(labels)
    known = np.asarray(known, dtype=bool)
    if labels.shape[0] != known.shape[0]:
        raise ValueError("labels and known flags must have the same row count")
    if original_labels is not None:
        original_labels = np.asarray(original_labels)
        if original_labels.shape[0] != labels.shape[0]:
            raise ValueError("original_labels must have the same row count as labels")

    selected = np.zeros(labels.shape[0], dtype=bool)
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, (label, is_known) in enumerate(zip(labels.tolist(), known.tolist())):
        if is_known or original_labels is None:
            bucket_label = int(label)
        else:
            bucket_label = int(original_labels[index])
        buckets.setdefault((int(is_known), bucket_label), []).append(index)

    train_unknown_categories: set[int] = set()
    if original_labels is not None:
        unknown_categories = sorted(key[1] for key in buckets if key[0] == 0)
        if len(unknown_categories) >= 2:
            ordered_categories = _stable_order([int(value) for value in unknown_categories], "unknown-category")
            train_unknown_categories = set(ordered_categories[: len(ordered_categories) // 2])

    for key in sorted(buckets):
        indices = _stable_order(buckets[key], f"{key[0]}:{key[1]}")
        if key[0] == 0 and train_unknown_categories:
            selected[indices] = key[1] not in train_unknown_categories
        else:
            midpoint = len(indices) // 2
            selected[indices[midpoint:]] = True

    _validate_slice(selected, known)
    return selected


def _stable_order(values: list[int], namespace: str) -> list[int]:
    return sorted(values, key=lambda value: _stable_digest(namespace, value))


def _stable_digest(namespace: str, value: int) -> str:
    payload = f"{SPLIT_SALT}:{namespace}:{value}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_slice(mask: np.ndarray, known: np.ndarray) -> None:
    if not mask.any():
        raise ValueError(f"{SLICE} slice selected no examples")
    if known[mask].sum() == 0 or (~known[mask]).sum() == 0:
        raise ValueError(f"{SLICE} slice requires both known and unknown examples")


def _validate_artifact_ground_truth(
    experiment: str,
    labels: np.ndarray,
    known: np.ndarray,
    original_labels: np.ndarray | None,
    known_classes_raw: str,
) -> None:
    if original_labels is None:
        return
    original_labels = np.asarray(original_labels, dtype=np.int64)
    if original_labels.shape[0] != labels.shape[0]:
        raise ValueError("original_labels must have the same row count as labels")

    if experiment == "cifar10_holdout":
        known_classes = _parse_known_classes(known_classes_raw)
        class_to_index = {cls: idx for idx, cls in enumerate(known_classes)}
        expected_known = np.asarray([int(label) in class_to_index for label in original_labels], dtype=bool)
        expected_labels = np.asarray([class_to_index.get(int(label), -1) for label in original_labels], dtype=np.int64)
        if not np.array_equal(known, expected_known):
            raise ValueError("cifar10_holdout artifact known flags do not match original_labels/known_classes")
        if not np.array_equal(labels, expected_labels):
            raise ValueError("cifar10_holdout artifact labels do not match original_labels/known_classes")
    elif experiment == "cifar10_osr":
        if not np.all(labels[~known] == -1):
            raise ValueError("cifar10_osr unknown rows must use label -1")
        if not np.all((labels[known] >= 0) & (labels[known] <= 9)):
            raise ValueError("cifar10_osr known rows must use CIFAR-10 labels in [0, 9]")
        if not np.all((original_labels[known] >= 0) & (original_labels[known] <= 9)):
            raise ValueError("cifar10_osr known rows must carry CIFAR-10 original labels in [0, 9]")
        if not np.array_equal(labels[known], original_labels[known]):
            raise ValueError("cifar10_osr known-row labels must match original CIFAR-10 labels")


def _parse_known_classes(raw: str) -> tuple[int, ...]:
    if raw in {"", "default"}:
        return (0, 1, 2, 3, 4, 5)
    known = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if len(set(known)) != len(known):
        raise ValueError(f"Duplicate class in known_classes metadata: {raw}")
    if any(cls < 0 or cls > 9 for cls in known):
        raise ValueError(f"CIFAR-10 known_classes metadata must be in [0, 9]: {raw}")
    return known


def _load_train_entries(path: str) -> dict[str, set[str]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    experiments = payload.get("experiments", {})
    if not isinstance(experiments, Mapping):
        raise ValueError(f"{path} must contain an experiments mapping")
    entries: dict[str, set[str]] = {}
    for experiment, body in experiments.items():
        if not isinstance(body, Mapping) or not isinstance(body.get("results"), Mapping):
            raise ValueError(f"{path} experiment {experiment!r} must contain a results mapping")
        entries[str(experiment)] = {str(method) for method in body["results"]}
    return entries


def _match_train_entries(
    scores: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    train_entries: dict[str, set[str]],
) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]]:
    matched: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"experiments": {}}
    missing: list[str] = []
    for experiment, methods in sorted(train_entries.items()):
        available = scores["experiments"].get(experiment, {}).get("results", {})
        matched["experiments"][experiment] = {"results": {}}
        for method in sorted(methods):
            if method not in available:
                missing.append(f"{experiment}/{method}")
            else:
                matched["experiments"][experiment]["results"][method] = available[method]
    if missing:
        raise ValueError(
            "Test slice could not score every method from scoring/scores_train.json: "
            + ", ".join(missing)
        )
    return matched


if __name__ == "__main__":
    main()
