#!/bin/bash
# Evaluate method artifacts on the visible train slice.
#
# Mirrors scripts/evaluate.sh:
#   ./evaluate_train.sh <artifact_or_dir> [more artifacts...]
# Defaults to recursively scoring .npz artifacts under outputs/.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring

if [ "$#" -lt 1 ]; then
  set -- outputs
fi

python -m eval.train.evaluate "$@" --output scoring/scores_train.json
