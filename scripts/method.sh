#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OUTPUT_DIR="outputs"
for ((i = 1; i <= $#; i++)); do
  if [ "${!i}" = "--output-dir" ]; then
    next=$((i + 1))
    OUTPUT_DIR="${!next}"
    break
  fi
done

python -m method.train_sphor "$@"
bash scripts/evaluate.sh "$OUTPUT_DIR"
