#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

# Extension retry: run a documented CIFAR-10 holdout trial split used in prior
# OSR literature. Existing CIFAR10->CIFAR100 artifacts remain under outputs/
# and are re-scored below.
HOLDOUT_KNOWN_CLASSES=0,1,3,4,5,9

bash scripts/baseline.sh \
  --output-dir outputs/ce_cifar10_holdout \
  --dataset cifar10_holdout \
  --known-classes "$HOLDOUT_KNOWN_CLASSES" \
  --epochs 80 \
  --max-train-per-class 5000 \
  --max-test-per-class 100 \
  --batch-size 256 \
  --num-workers 2

python -m method.train_sphor \
  --output-dir outputs/sphor_cifar10_holdout \
  --method-name sphor \
  --dataset cifar10_holdout \
  --known-classes "$HOLDOUT_KNOWN_CLASSES" \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  --max-train-per-class 5000 \
  --max-test-per-class 100 \
  --batch-size 256 \
  --num-workers 2

python -m method.train_sphor \
  --output-dir outputs/sphor_no_orthogonal_cifar10_holdout \
  --method-name sphor_no_orthogonal \
  --dataset cifar10_holdout \
  --known-classes "$HOLDOUT_KNOWN_CLASSES" \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  --max-train-per-class 5000 \
  --max-test-per-class 100 \
  --batch-size 256 \
  --num-workers 2 \
  --no-orthogonal

bash scripts/evaluate.sh outputs
python validate.py --compare
