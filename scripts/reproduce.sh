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

cd /home/user

COMMON=(--batch-size 256 --num-workers 2 --max-train-per-class 5000 --max-test-per-class 100)

bash scripts/baseline.sh \
  --output-dir outputs/ce_cifar10_osr \
  --dataset cifar10_cifar100 \
  --epochs 80 \
  "${COMMON[@]}"

bash scripts/method.sh \
  --output-dir outputs/sphor_cifar10_osr \
  --method-name sphor \
  --dataset cifar10_cifar100 \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}"

python -m method.train_sphor \
  --output-dir outputs/sphor_no_orthogonal_cifar10_osr \
  --method-name sphor_no_orthogonal \
  --dataset cifar10_cifar100 \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}" \
  --no-orthogonal

bash scripts/baseline.sh \
  --output-dir outputs/ce_cifar10_holdout \
  --dataset cifar10_holdout \
  --epochs 80 \
  "${COMMON[@]}"

bash scripts/method.sh \
  --output-dir outputs/sphor_cifar10_holdout \
  --method-name sphor \
  --dataset cifar10_holdout \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}"

python -m method.train_sphor \
  --output-dir outputs/sphor_no_orthogonal_cifar10_holdout \
  --method-name sphor_no_orthogonal \
  --dataset cifar10_holdout \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}" \
  --no-orthogonal

bash scripts/evaluate.sh outputs
