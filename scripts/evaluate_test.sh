#!/bin/bash
# Evaluate method artifacts on the held-out test slice.
#
# Mirrors scripts/evaluate.sh:
#   ./evaluate_test.sh <artifact_or_dir> [more artifacts...]
# Defaults to recursively scoring .npz artifacts under outputs/. When
# scoring/scores_train.json exists, the test report is restricted to the same
# experiment/method entries so train/test comparisons are aligned.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring

if [ "$#" -lt 1 ]; then
  set -- outputs
fi

python -m eval.test.evaluate "$@" --output scoring/scores_test.json --train-scores scoring/scores_train.json
