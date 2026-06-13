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

set -e

cd /home/user

bash scripts/download.sh

rm -rf outputs/ce_cifar10_osr outputs/sphor_cifar10_osr

python -m baseline.train_ce \
  --dataset cifar10_cifar100 \
  --epochs 40 \
  --max-train-per-class 5000 \
  --max-test-per-class 100 \
  --batch-size 256 \
  --num-workers 2

python -m method.train_sphor \
  --dataset cifar10_cifar100 \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  --max-train-per-class 5000 \
  --max-test-per-class 100 \
  --batch-size 256 \
  --num-workers 2

bash scripts/evaluate.sh outputs
python validate.py --compare
