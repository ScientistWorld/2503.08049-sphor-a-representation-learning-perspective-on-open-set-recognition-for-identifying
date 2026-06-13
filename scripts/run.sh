#!/bin/bash
# Rerun the core CIFAR10->CIFAR100 SpHOR artifacts with a strictly frozen
# Stage-2 encoder, then add Mixup/label-smoothing representation ablations.

set -euo pipefail

cd /home/user

COMMON=(--dataset cifar10_cifar100 --batch-size 256 --num-workers 2 --max-train-per-class 5000 --max-test-per-class 100)

python -m method.train_sphor \
  --output-dir outputs/sphor_cifar10_osr \
  --method-name sphor \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}"

python -m method.train_sphor \
  --output-dir outputs/sphor_no_orthogonal_cifar10_osr \
  --method-name sphor_no_orthogonal \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}" \
  --no-orthogonal

python -m method.train_sphor \
  --output-dir outputs/sphor_ls_only_cifar10_osr \
  --method-name sphor_ls_only \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}" \
  --no-mixup

python -m method.train_sphor \
  --output-dir outputs/sphor_mixup_only_cifar10_osr \
  --method-name sphor_mixup_only \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}" \
  --label-smoothing 0.0

python -m method.train_sphor \
  --output-dir outputs/sphor_plain_cifar10_osr \
  --method-name sphor_plain \
  --stage1-epochs 80 \
  --stage2-epochs 25 \
  "${COMMON[@]}" \
  --label-smoothing 0.0 \
  --no-mixup

bash scripts/evaluate.sh outputs
bash scripts/evaluate_train.sh outputs
bash scripts/evaluate_test.sh outputs
python validate.py --compare
