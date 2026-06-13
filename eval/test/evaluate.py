"""Held-out test-slice scorer for method-agnostic OSR artifacts.

This evaluator mirrors ``scripts/evaluate.sh`` and complements
``eval.train.evaluate`` without importing from it. When ``scores_train.json`` is
present, the output is filtered and checked so the test slice reports the same
experiment/method keys that were visible during train-slice development.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np

from eval.load_artifacts import load_artifact
from eval.metrics import compute_metrics


SLICE = "test"
SPLIT_SEED = 250308049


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
        mask = _slice_mask(labels, known)

        metrics = compute_metrics(logits[mask], labels[mask], known[mask], features[mask])
        scores["experiments"].setdefault(experiment, {"results": {}})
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


def _slice_mask(labels: np.ndarray, known: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    known = np.asarray(known, dtype=bool)
    if labels.shape[0] != known.shape[0]:
        raise ValueError("labels and known flags must have the same row count")

    rng = np.random.default_rng(SPLIT_SEED)
    selected = np.zeros(labels.shape[0], dtype=bool)
    buckets: dict[tuple[int, int], list[int]] = {}
    for index, (label, is_known) in enumerate(zip(labels.tolist(), known.tolist())):
        buckets.setdefault((int(is_known), int(label)), []).append(index)

    for key in sorted(buckets):
        indices = np.asarray(buckets[key], dtype=np.int64)
        shuffled = rng.permutation(indices)
        midpoint = len(shuffled) // 2
        selected[shuffled[midpoint:]] = True

    _validate_slice(selected, known)
    return selected


def _validate_slice(mask: np.ndarray, known: np.ndarray) -> None:
    if not mask.any():
        raise ValueError(f"{SLICE} slice selected no examples")
    if known[mask].sum() == 0 or (~known[mask]).sum() == 0:
        raise ValueError(f"{SLICE} slice requires both known and unknown examples")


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
