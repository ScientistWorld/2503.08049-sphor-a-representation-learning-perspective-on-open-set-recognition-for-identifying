"""Command-line entry point for reusable open-set recognition evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable

import numpy as np

from eval.load_artifacts import load_artifact
from eval.metrics import compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OSR artifacts.")
    parser.add_argument(
        "artifacts",
        nargs="*",
        default=["outputs"],
        help="Artifact files or directories. Directories are searched recursively for .npz files.",
    )
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    scores: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"experiments": {}}
    for artifact_path in _iter_artifacts(args.artifacts):
        artifact = load_artifact(str(artifact_path))
        raw = np.load(artifact_path, allow_pickle=True) if artifact_path.suffix == ".npz" else {}
        experiment = _metadata(raw, "experiment", "cifar10_osr")
        method = _metadata(raw, "method", artifact_path.stem)

        metrics = compute_metrics(
            np.asarray(artifact.logits),
            np.asarray(artifact.labels),
            np.asarray(artifact.known),
            np.asarray(artifact.features),
        )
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


if __name__ == "__main__":
    main()
