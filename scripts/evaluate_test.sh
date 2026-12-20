#!/bin/bash
# Hidden test: score every method under outputs/ (no arguments).
#
# Each directory outputs/<method>/ is a method; for every experiment it should
# hold <experiment>/model.pt (a TorchScript module, see briefing/evaluation.md).
# The scorer in eval/test/ builds the test inputs and labels itself, runs each
# module, and recomputes every metric. Missing or failed submissions get the
# worst value of every scored metric. Old score files are deleted first.
#
# Writes scoring/scores_test.json (ranked metrics) and
# scoring/diagnostics_test.json (unranked feature diagnostics, run status).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring
rm -f scoring/scores_test.json scoring/diagnostics_test.json

python -m eval.test.evaluate --outputs outputs --output scoring/scores_test.json --diagnostics scoring/diagnostics_test.json
