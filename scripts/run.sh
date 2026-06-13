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
  --epochs 8 \
  --max-train-per-class 800 \
  --max-test-per-class 300 \
  --batch-size 256

python -m method.train_sphor \
  --stage1-epochs 12 \
  --stage2-epochs 6 \
  --max-train-per-class 800 \
  --max-test-per-class 300 \
  --batch-size 256

bash scripts/evaluate.sh outputs
python validate.py --compare
