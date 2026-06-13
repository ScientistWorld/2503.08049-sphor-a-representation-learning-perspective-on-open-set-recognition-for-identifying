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

python -m method.train_sphor \
  --output-dir outputs/sphor_no_orthogonal_cifar10_osr \
  --method-name sphor_no_orthogonal \
  --dataset cifar10_cifar100 \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  --max-train-per-class 5000 \
  --max-test-per-class 100 \
  --batch-size 256 \
  --num-workers 2 \
  --no-orthogonal

bash scripts/evaluate.sh outputs
python validate.py --compare
