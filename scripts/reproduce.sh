#!/bin/bash
# Reproduce the gym's reference results end to end (resumable).
#
# Trains, for both experiments (cifar10_osr, cifar10_holdout), seed 0:
#   outputs/sphor/<exp>                SpHOR (80 stage-one + 25 stage-two epochs)
#   outputs/sphor_no_orthogonal/<exp>  SpHOR without the orthogonality regularizer
#   outputs/ce_baseline/<exp>          cross-entropy MaxLogit baseline (80 epochs)
# then scores them with scripts/evaluate.sh, evaluate_train.sh and evaluate_test.sh.
# Runs train one at a time, each alone on the first visible GPU, so no other
# process shares the device or the CPU data loaders with a reference run. A run
# whose model.pt already exists is skipped (resumable).
#
# Assumes the container is built and scripts/download.sh has fetched the data.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

bash scripts/download.sh   # no network needed once the archives exist; builds the dev split
mkdir -p logs

NGPU="$(python -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 0)"
if [ "$NGPU" -gt 0 ]; then DEVICE=cuda:0; else DEVICE=cpu; fi
NPROC="$(nproc)"
WORKERS="${WORKERS:-$(( NPROC > 10 ? 8 : (NPROC > 3 ? NPROC - 2 : 1) ))}"

run_one() {  # run_one <method> <experiment>
  local method="$1" exp="$2"
  local out="outputs/$method/$exp"
  if [ -s "$out/model.pt" ]; then
    echo "[reproduce] skip $out (model.pt exists)"
    return 0
  fi
  echo "[reproduce] $out start $(date -Is) device=$DEVICE workers=$WORKERS"
  case "$method" in
    sphor)
      bash scripts/method.sh --experiment "$exp" --output-dir "$out" --method-name sphor \
        --stage1-epochs 80 --stage2-epochs 25 --seed 0 --num-workers "$WORKERS" --device "$DEVICE" ;;
    sphor_no_orthogonal)
      bash scripts/method.sh --experiment "$exp" --output-dir "$out" --method-name sphor_no_orthogonal \
        --stage1-epochs 80 --stage2-epochs 25 --seed 0 --num-workers "$WORKERS" --device "$DEVICE" --no-orthogonal ;;
    ce_baseline)
      bash scripts/baseline.sh --experiment "$exp" --output-dir "$out" \
        --epochs 80 --seed 0 --num-workers "$WORKERS" --device "$DEVICE" ;;
  esac > "logs/train_${method}_${exp}.log" 2>&1
  local rc=$?
  echo "[reproduce] $out finished rc=$rc $(date -Is)"
  return "$rc"
}

STATUS=0
for job in "sphor cifar10_osr" "ce_baseline cifar10_osr" "sphor_no_orthogonal cifar10_osr" \
           "sphor cifar10_holdout" "ce_baseline cifar10_holdout" "sphor_no_orthogonal cifar10_holdout"; do
  # shellcheck disable=SC2086
  run_one $job || { echo "[reproduce] FAILED: $job (see logs/)"; STATUS=1; }
done

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare || true
exit "$STATUS"
