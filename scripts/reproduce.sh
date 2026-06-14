#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

COMMON=(--batch-size 256 --num-workers 2 --max-train-per-class 5000 --max-test-per-class 100)
HOLDOUT_KNOWN_CLASSES=0,1,3,4,5,9
OFFICIAL_OUTPUTS=(
  outputs/ce_cifar10_osr
  outputs/sphor_cifar10_osr
  outputs/sphor_no_orthogonal_cifar10_osr
  outputs/ce_cifar10_holdout
  outputs/sphor_cifar10_holdout
  outputs/sphor_no_orthogonal_cifar10_holdout
)

run_if_missing() {
  local output_dir="$1"
  local artifact="$2"
  shift 2
  if [ -s "$output_dir/$artifact" ] && [ -s "$output_dir/run_config.json" ]; then
    echo "Skipping existing artifact: $output_dir/$artifact"
    return 0
  fi
  "$@"
}

run_if_missing outputs/ce_cifar10_osr cifar10_osr_ce_baseline.npz \
  bash scripts/baseline.sh \
  --output-dir outputs/ce_cifar10_osr \
  --dataset cifar10_cifar100 \
  --epochs 80 \
  "${COMMON[@]}"

run_if_missing outputs/sphor_cifar10_osr cifar10_osr_sphor.npz \
  bash scripts/method.sh \
  --output-dir outputs/sphor_cifar10_osr \
  --method-name sphor \
  --dataset cifar10_cifar100 \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}"

run_if_missing outputs/sphor_no_orthogonal_cifar10_osr cifar10_osr_sphor.npz \
  python -m method.train_sphor \
  --output-dir outputs/sphor_no_orthogonal_cifar10_osr \
  --method-name sphor_no_orthogonal \
  --dataset cifar10_cifar100 \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}" \
  --no-orthogonal

run_if_missing outputs/ce_cifar10_holdout cifar10_osr_ce_baseline.npz \
  bash scripts/baseline.sh \
  --output-dir outputs/ce_cifar10_holdout \
  --dataset cifar10_holdout \
  --known-classes "$HOLDOUT_KNOWN_CLASSES" \
  --epochs 80 \
  "${COMMON[@]}"

run_if_missing outputs/sphor_cifar10_holdout cifar10_osr_sphor.npz \
  bash scripts/method.sh \
  --output-dir outputs/sphor_cifar10_holdout \
  --method-name sphor \
  --dataset cifar10_holdout \
  --known-classes "$HOLDOUT_KNOWN_CLASSES" \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}"

run_if_missing outputs/sphor_no_orthogonal_cifar10_holdout cifar10_osr_sphor.npz \
  python -m method.train_sphor \
  --output-dir outputs/sphor_no_orthogonal_cifar10_holdout \
  --method-name sphor_no_orthogonal \
  --dataset cifar10_holdout \
  --known-classes "$HOLDOUT_KNOWN_CLASSES" \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}" \
  --no-orthogonal

bash scripts/evaluate.sh "${OFFICIAL_OUTPUTS[@]}"
bash scripts/evaluate_train.sh "${OFFICIAL_OUTPUTS[@]}"
bash scripts/evaluate_test.sh "${OFFICIAL_OUTPUTS[@]}"
python validate.py --compare
