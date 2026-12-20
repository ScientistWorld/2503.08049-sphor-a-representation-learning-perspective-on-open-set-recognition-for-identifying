#!/bin/bash
# Train the paper's method (SpHOR) on one experiment and write its submission.
#
# Usage:
#   bash scripts/method.sh --experiment cifar10_osr --output-dir outputs/sphor/cifar10_osr [train_sphor args...]
# Writes <output-dir>/model.pt (scored by scripts/evaluate*.sh), checkpoint.pt, run_config.json.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python -m method.train_sphor "$@"
