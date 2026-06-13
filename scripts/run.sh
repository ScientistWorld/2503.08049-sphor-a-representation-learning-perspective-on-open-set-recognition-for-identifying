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

bash scripts/baseline.sh \
  --dataset cifar10_cifar100 \
  --epochs 20 \
  --max-train-per-class 1000 \
  --max-test-per-class 500 \
  --batch-size 256 \
  --num-workers 2

python -m method.train_sphor \
  --output-dir outputs/sphor_cifar10_osr \
  --method-name sphor \
  --dataset cifar10_cifar100 \
  --stage1-epochs 20 \
  --stage2-epochs 8 \
  --max-train-per-class 1000 \
  --max-test-per-class 500 \
  --batch-size 256 \
  --num-workers 2

python -m method.train_sphor \
  --output-dir outputs/sphor_no_orthogonal_cifar10_osr \
  --method-name sphor_no_orthogonal \
  --dataset cifar10_cifar100 \
  --stage1-epochs 20 \
  --stage2-epochs 8 \
  --max-train-per-class 1000 \
  --max-test-per-class 500 \
  --batch-size 256 \
  --num-workers 2 \
  --no-orthogonal

bash scripts/evaluate.sh outputs
python validate.py --compare
