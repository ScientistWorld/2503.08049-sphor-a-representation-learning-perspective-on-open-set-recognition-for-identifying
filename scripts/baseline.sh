#!/bin/bash
# Train the cross-entropy (MaxLogit) baseline on one experiment and write its submission.
#
# Usage:
#   bash scripts/baseline.sh --experiment cifar10_osr --output-dir outputs/ce_baseline/cifar10_osr [train_ce args...]
# Writes <output-dir>/model.pt (scored by scripts/evaluate*.sh), checkpoint.pt, run_config.json.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python -m baseline.train_ce "$@"
