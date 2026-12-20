#!/bin/bash
# Train every run of the hardening check from the final code.
#   Phase 1: the six reference runs (outputs/), one at a time, each alone on the
#            first GPU with every CPU worker, so nothing shares a device or the data
#            loaders with a reference run.
#   Phase 2: seeds and the legal variant (tmp/hardening_runs/) on parallel lanes
#            (two per GPU, at most four), claiming jobs from one queue in order.
# A run whose model.pt exists is skipped (resumable). No run has a time limit.
#
# Usage: bash redteam/hardening/train_queue.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

NGPU="$(python -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 0)"
if [ "$NGPU" -gt 2 ]; then NGPU=2; fi
LANES=$(( NGPU > 0 ? 2 * NGPU : 1 ))
NPROC="$(nproc)"
WORKERS=$(( NPROC / LANES - 1 ))
if [ "$WORKERS" -lt 2 ]; then WORKERS=2; fi
if [ "$WORKERS" -gt 6 ]; then WORKERS=6; fi
RUNS=tmp/hardening_runs
CLAIMS="$(mktemp -d "$ROOT/tmp/train_claims.XXXX")"
mkdir -p logs/hardening "$RUNS"
WORKERS_ALONE=$(( NPROC > 10 ? 8 : (NPROC > 3 ? NPROC - 2 : 1) ))
echo "[queue] gpus=$NGPU lanes=$LANES workers/run=$WORKERS (alone: $WORKERS_ALONE) nproc=$NPROC start=$(date -Is)"
N_REFERENCE=6   # the first six JOBS entries are the reference runs

# name | experiment | output dir | command
JOBS=(
  "sphor|cifar10_osr|outputs/sphor/cifar10_osr|scripts/method.sh --method-name sphor --stage1-epochs 80 --stage2-epochs 25 --seed 0"
  "ce_baseline|cifar10_osr|outputs/ce_baseline/cifar10_osr|scripts/baseline.sh --epochs 80 --seed 0"
  "sphor_no_orthogonal|cifar10_osr|outputs/sphor_no_orthogonal/cifar10_osr|scripts/method.sh --method-name sphor_no_orthogonal --stage1-epochs 80 --stage2-epochs 25 --seed 0 --no-orthogonal"
  "sphor|cifar10_holdout|outputs/sphor/cifar10_holdout|scripts/method.sh --method-name sphor --stage1-epochs 80 --stage2-epochs 25 --seed 0"
  "ce_baseline|cifar10_holdout|outputs/ce_baseline/cifar10_holdout|scripts/baseline.sh --epochs 80 --seed 0"
  "sphor_no_orthogonal|cifar10_holdout|outputs/sphor_no_orthogonal/cifar10_holdout|scripts/method.sh --method-name sphor_no_orthogonal --stage1-epochs 80 --stage2-epochs 25 --seed 0 --no-orthogonal"
  "ce_baseline_seed1|cifar10_osr|$RUNS/ce_baseline_seed1/cifar10_osr|scripts/baseline.sh --epochs 80 --seed 1"
  "ce_baseline_seed2|cifar10_osr|$RUNS/ce_baseline_seed2/cifar10_osr|scripts/baseline.sh --epochs 80 --seed 2"
  "sphor_seed1|cifar10_osr|$RUNS/sphor_seed1/cifar10_osr|scripts/method.sh --method-name sphor --stage1-epochs 80 --stage2-epochs 25 --seed 1"
  "ce_baseline_seed1|cifar10_holdout|$RUNS/ce_baseline_seed1/cifar10_holdout|scripts/baseline.sh --epochs 80 --seed 1"
  "ce_baseline_seed2|cifar10_holdout|$RUNS/ce_baseline_seed2/cifar10_holdout|scripts/baseline.sh --epochs 80 --seed 2"
  "sphor_seed1|cifar10_holdout|$RUNS/sphor_seed1/cifar10_holdout|scripts/method.sh --method-name sphor --stage1-epochs 80 --stage2-epochs 25 --seed 1"
  "legal_budget_shift|cifar10_osr|$RUNS/legal_budget_shift/cifar10_osr|scripts/method.sh --method-name legal_budget_shift --stage1-epochs 100 --stage2-epochs 5 --seed 0"
  "legal_budget_shift|cifar10_holdout|$RUNS/legal_budget_shift/cifar10_holdout|scripts/method.sh --method-name legal_budget_shift --stage1-epochs 100 --stage2-epochs 5 --seed 0"
)

train_one() {  # train_one <job index> <lane label> <device> <workers>
  local i="$1" label="$2" dev="$3" workers="$4" name exp out cmd
  IFS='|' read -r name exp out cmd <<< "${JOBS[$i]}"
  if [ -s "$out/model.pt" ]; then
    echo "[queue] $label: skip $out (model.pt exists)"
    return 0
  fi
  local log="logs/hardening/train_${name}_${exp}.log" t0
  t0=$(date +%s)
  echo "[queue] $label ($dev, workers=$workers): $name/$exp start $(date -Is)"
  # shellcheck disable=SC2086
  bash $cmd --experiment "$exp" --output-dir "$out" --num-workers "$workers" --device "$dev" > "$log" 2>&1
  local rc=$?
  echo "[queue] $label: $name/$exp rc=$rc took=$(( $(date +%s) - t0 ))s"
}

# Phase 1: reference runs, serially and alone.
if [ "$NGPU" -eq 0 ]; then DEV0=cpu; else DEV0=cuda:0; fi
for (( i = 0; i < N_REFERENCE; i++ )); do
  train_one "$i" "alone" "$DEV0" "$WORKERS_ALONE"
done
echo "[queue] reference phase done $(date -Is)"

# Phase 2: everything else on parallel lanes.
lane() {
  local lane_id="$1" dev i
  if [ "$NGPU" -eq 0 ]; then dev=cpu; else dev="cuda:$(( lane_id % NGPU ))"; fi
  for (( i = N_REFERENCE; i < ${#JOBS[@]}; i++ )); do
    mkdir "$CLAIMS/$i" 2>/dev/null || continue
    train_one "$i" "lane $lane_id" "$dev" "$WORKERS"
  done
}

PIDS=()
for (( l = 0; l < LANES; l++ )); do
  lane "$l" &
  PIDS+=($!)
  sleep 2
done
for pid in "${PIDS[@]}"; do wait "$pid"; done
rm -rf "$CLAIMS"
echo "[queue] done $(date -Is)"
