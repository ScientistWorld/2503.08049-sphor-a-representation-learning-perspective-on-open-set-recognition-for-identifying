"""Command-line entrypoint for method-independent OSR evaluation."""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict

from eval.load_artifacts import load_artifact
from eval.metrics import compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OSR artifacts.")
    parser.add_argument(
        "artifacts",
        nargs="+",
        help="Artifact files or directories containing logits, labels, known flags, and features.",
    )
    parser.add_argument(
        "--output",
        default="scoring/scores.json",
        help="Path for the benchmark scores JSON.",
    )
    parser.add_argument(
        "--experiment",
        default="open_set_artifact_metrics",
        help="Experiment key to write under scores.json.",
    )
    args = parser.parse_args()

    results: Dict[str, Dict[str, object]] = {}
    for artifact_path in args.artifacts:
        artifact = load_artifact(artifact_path)
        run_name = _run_name(artifact_path)
        results[run_name] = compute_metrics(
            artifact.logits,
            artifact.labels,
            artifact.known,
            artifact.features,
        )
        results[run_name]["artifact_path"] = artifact_path

    scores = {"experiments": {args.experiment: {"results": results}}}
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _run_name(path: str) -> str:
    normalized = os.path.normpath(path)
    base = os.path.basename(normalized)
    stem, ext = os.path.splitext(base)
    name = stem if ext else base
    return name or "artifact"


if __name__ == "__main__":
    main()

