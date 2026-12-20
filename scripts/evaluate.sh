#!/bin/bash
# Evaluation script: the standard way to score work in this environment.
#
# Scores every method directory under outputs/ (or the directory given as the
# first argument) on the visible development slice and writes
# scoring/scores.json (ranked metrics) and scoring/diagnostics.json (unranked
# feature diagnostics and run status). Uses only code in eval/; never imports
# method/.
#
# Submission format: outputs/<method>/<experiment>/model.pt, a TorchScript
# module mapping float32 [B,3,32,32] RGB images in [0,1] to a dict with
# "logits" [B,C] (required), "score" [B] (optional, higher = known) and
# "features" [B,D] (optional). See briefing/evaluation.md.
#
# Usage:
#   bash scripts/evaluate.sh            # all methods under outputs/
#   bash scripts/evaluate.sh my_outputs # all methods under my_outputs/

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUTPUTS_DIR="${1:-outputs}"
mkdir -p scoring
python -m eval.train.evaluate --outputs "$OUTPUTS_DIR" --output scoring/scores.json --diagnostics scoring/diagnostics.json
