"""Hidden-test scorer for open-set recognition submissions.

Usage (no arguments needed): ``python -m eval.test.evaluate``

* Every directory directly under ``outputs/`` is a method (names starting with
  ``.`` or ``_`` are skipped). A method is scored on every experiment; a
  missing, unloadable, malformed or non-per-sample submission, or one that
  fails the task, gets the worst value of every scored metric.
* The scorer builds the test images from the packed CIFAR archives in
  ``eval/test/downloads/``, runs each submitted TorchScript module itself, and
  only afterwards builds the ground truth. Nothing the method wrote other than
  the module is read.
* Ranked numbers go to ``scoring/scores_test.json``; unranked feature
  diagnostics and run status go to ``scoring/diagnostics_test.json``. Both
  files are removed before scoring starts, so a stale file never survives.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Dict, List

from eval.test import split
from eval.test.osr_scoring import (
    DIAGNOSTIC_METRICS,
    WORST_DIAGNOSTIC,
    WORST_SCORED,
    SubmissionError,
    diagnostic_metrics,
    run_submission,
    scored_metrics,
    task_failure,
)

MODEL_FILE = "model.pt"


def discover_methods(outputs: Path) -> List[str]:
    if not outputs.is_dir():
        return []
    return sorted(
        p.name for p in outputs.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score every method under outputs/ on the hidden test.")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--diagnostics", default="scoring/diagnostics_test.json")
    parser.add_argument("--downloads", default=str(split.DOWNLOADS))
    args = parser.parse_args()

    out_path, diag_path = Path(args.output), Path(args.diagnostics)
    for stale in (out_path, diag_path):
        if stale.exists():
            stale.unlink()

    outputs = Path(args.outputs)
    downloads = Path(args.downloads)
    methods = discover_methods(outputs)
    experiments = list(split.EXPERIMENTS)

    # 1) Run every submission on the test images. Labels are not built yet.
    inputs = split.build_split(downloads, "hidden")
    images = {exp: inputs[exp]["images"] for exp in experiments}
    del inputs
    runs: Dict[str, Dict[str, object]] = {exp: {} for exp in experiments}
    for method in methods:
        for exp in experiments:
            path = outputs / method / exp / MODEL_FILE
            try:
                runs[exp][method] = run_submission(path, images[exp], split.num_classes(exp))
            except SubmissionError as exc:
                runs[exp][method] = f"failed: {exc}"
            except Exception as exc:  # noqa: BLE001 - a crashing submission is a failed run
                runs[exp][method] = f"failed: {type(exc).__name__}: {exc}"
                traceback.print_exc()
            print(f"[hidden-test] {method}/{exp}: {runs[exp][method] if isinstance(runs[exp][method], str) else 'ran'}", flush=True)
    del images

    # 2) Ground truth, built only after every submission has returned.
    truth = split.build_split(downloads, "hidden")

    scores = {"experiments": {}}
    diagnostics = {"experiments": {}}
    for exp in experiments:
        labels, known = truth[exp]["labels"], truth[exp]["known"]
        scores["experiments"][exp] = {"results": {}}
        diagnostics["experiments"][exp] = {"results": {}, "rows": {"known": int(known.sum()), "unknown": int((~known).sum())}}
        for method in methods:
            run = runs[exp][method]
            status = "ok"
            if isinstance(run, str):
                metrics, diag, status = dict(WORST_SCORED), dict(WORST_DIAGNOSTIC), run
            else:
                metrics = scored_metrics(run.logits, run.score, labels, known)
                reason = task_failure(metrics, split.num_classes(exp))
                if reason is not None:
                    status = f"failed: {reason}"
                    metrics, diag = dict(WORST_SCORED), dict(WORST_DIAGNOSTIC)
                else:
                    diag = diagnostic_metrics(run.features, labels, known)
                diag["score_source"] = run.score_source
            scores["experiments"][exp]["results"][method] = metrics
            diag["status"] = status
            diagnostics["experiments"][exp]["results"][method] = diag

    _write_json(out_path, scores)
    _write_json(diag_path, diagnostics)
    print(f"[hidden-test] scored {len(methods)} method(s) on {len(experiments)} experiment(s) -> {out_path}")


if __name__ == "__main__":
    main()
