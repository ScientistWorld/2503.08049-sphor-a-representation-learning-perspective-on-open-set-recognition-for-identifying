"""Visible train-slice scorer for method-agnostic OSR artifacts.

This evaluator mirrors ``scripts/evaluate.sh``: it reads already-produced
artifacts, scores every discovered method, and writes a scores JSON. The slice
is a deterministic stratified half of each artifact's rows, keyed by known flag
and label, so methods cannot improve this score by changing evaluator code.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable

import numpy as np

from eval.load_artifacts import load_artifact
from eval.metrics import compute_metrics


SLICE = "train"
SPLIT_SEED = 250308049


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OSR artifacts on the train slice.")
    parser.add_argument(
        "artifacts",
        nargs="*",
        default=["outputs"],
        help="Artifact files or directories. Directories are searched recursively for .npz files.",
    )
    parser.add_argument("--output", default="scoring/scores_train.json")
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
        selected[shuffled[:midpoint]] = True

    _validate_slice(selected, known)
    return selected


def _validate_slice(mask: np.ndarray, known: np.ndarray) -> None:
    if not mask.any():
        raise ValueError(f"{SLICE} slice selected no examples")
    if known[mask].sum() == 0 or (~known[mask]).sum() == 0:
        raise ValueError(f"{SLICE} slice requires both known and unknown examples")


if __name__ == "__main__":
    main()
