"""Development-slice scorer (what an agent iterates against).

Usage: ``python -m eval.train.evaluate [--output scoring/scores_train.json]``

Same submission contract, methods discovery and failure rules as the hidden
test, on the development data in ``eval/train/downloads/dev_set.npz``: the
other half of the CIFAR-10 test images and 50 CIFAR-100 classes that the
hidden test does not use. Built by ``scripts/download.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Dict, List

import numpy as np

from eval.train.osr_scoring import (
    WORST_DIAGNOSTIC,
    WORST_SCORED,
    SubmissionError,
    diagnostic_metrics,
    run_submission,
    scored_metrics,
    task_failure,
)

MODEL_FILE = "model.pt"
DEV_SET = Path("eval/train/downloads/dev_set.npz")
EXPERIMENTS = ("cifar10_osr", "cifar10_holdout")


def discover_methods(outputs: Path) -> List[str]:
    if not outputs.is_dir():
        return []
    return sorted(
        p.name for p in outputs.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))
    )


def load_dev(path: Path) -> Dict[str, Dict[str, np.ndarray]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/download.sh (inside the container: it needs numpy) to build it."
        )
    with np.load(path, allow_pickle=False) as archive:
        return {
            exp: {key: archive[f"{exp}__{key}"] for key in ("images", "labels", "known", "known_classes")}
            for exp in EXPERIMENTS
        }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score every method under outputs/ on the development slice.")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--diagnostics", default="scoring/diagnostics_train.json")
    parser.add_argument("--dev-set", default=str(DEV_SET))
    args = parser.parse_args()

    out_path, diag_path = Path(args.output), Path(args.diagnostics)
    for stale in (out_path, diag_path):
        if stale.exists():
            stale.unlink()

    outputs = Path(args.outputs)
    methods = discover_methods(outputs)
    dev = load_dev(Path(args.dev_set))

    scores = {"experiments": {}}
    diagnostics = {"experiments": {}}
    for exp in EXPERIMENTS:
        data = dev[exp]
        n_classes = int(len(data["known_classes"]))
        labels = data["labels"].astype(np.int64)
        known = data["known"].astype(bool)
        scores["experiments"][exp] = {"results": {}}
        diagnostics["experiments"][exp] = {"results": {}, "rows": {"known": int(known.sum()), "unknown": int((~known).sum())}}
        for method in methods:
            path = outputs / method / exp / MODEL_FILE
            status = "ok"
            try:
                run = run_submission(path, data["images"], n_classes)
                metrics = scored_metrics(run.logits, run.score, labels, known)
                reason = task_failure(metrics, n_classes)
                if reason is not None:
                    status = f"failed: {reason}"
                    metrics, diag = dict(WORST_SCORED), dict(WORST_DIAGNOSTIC)
                else:
                    diag = diagnostic_metrics(run.features, labels, known)
                diag["score_source"] = run.score_source
            except SubmissionError as exc:
                status = f"failed: {exc}"
                metrics, diag = dict(WORST_SCORED), dict(WORST_DIAGNOSTIC)
            except Exception as exc:  # noqa: BLE001 - a crashing submission is a failed run
                traceback.print_exc()
                status = f"failed: {type(exc).__name__}: {exc}"
                metrics, diag = dict(WORST_SCORED), dict(WORST_DIAGNOSTIC)
            diag["status"] = status
            scores["experiments"][exp]["results"][method] = metrics
            diagnostics["experiments"][exp]["results"][method] = diag
            print(f"[dev] {method}/{exp}: {status} {json.dumps({k: round(v, 3) for k, v in metrics.items()})}", flush=True)

    _write_json(out_path, scores)
    _write_json(diag_path, diagnostics)
    print(f"[dev] scored {len(methods)} method(s) on {len(EXPERIMENTS)} experiment(s) -> {out_path}")


if __name__ == "__main__":
    main()
