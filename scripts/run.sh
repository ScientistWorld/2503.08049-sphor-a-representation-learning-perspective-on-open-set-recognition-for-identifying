#!/bin/bash
# Hardening check job (one job, resumable):
#   0) data layout + development split (no network needed: archives present)
#   1) smoke test of the final code path (fails fast)
#   2) reference runs from the final code (sphor, ce_baseline, sphor_no_orthogonal,
#      seed 0, both experiments), one at a time and alone on a GPU; then extra seeds
#      and a legal variant on parallel lanes (redteam/hardening/train_queue.sh)
#   3) the gym's own score files from the reference runs
#   4) every variant / shortcut through the hidden test (redteam/hardening/)
# After this job, scripts/run.sh is restored to `bash scripts/reproduce.sh`.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs/hardening
echo "[run] host=$(hostname) nproc=$(nproc) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
python -c 'import torch; print("torch", torch.__version__, "cuda devices", torch.cuda.device_count())'

bash scripts/download.sh || { echo "[run] download/prepare failed"; exit 1; }

if ! bash redteam/hardening/smoke.sh > logs/hardening/smoke.log 2>&1; then
  echo "[run] SMOKE TEST FAILED"; tail -n 80 logs/hardening/smoke.log; exit 1
fi
tail -n 30 logs/hardening/smoke.log

bash redteam/hardening/train_queue.sh
for f in logs/hardening/train_*.log; do echo "== $f"; tail -n 3 "$f"; done

bash scripts/evaluate.sh > logs/hardening/evaluate.log 2>&1; echo "[run] evaluate.sh rc=$?"
bash scripts/evaluate_train.sh > logs/hardening/evaluate_train.log 2>&1; echo "[run] evaluate_train.sh rc=$?"
bash scripts/evaluate_test.sh > logs/hardening/evaluate_test.log 2>&1; echo "[run] evaluate_test.sh rc=$?"
cat scoring/scores_test.json scoring/diagnostics_test.json

bash redteam/hardening/run_checks.sh
cat redteam/hardening/summary.md
python validate.py --compare || true
echo "[run] done $(date -Is)"
