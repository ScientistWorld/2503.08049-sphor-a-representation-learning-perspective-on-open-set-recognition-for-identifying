#!/bin/bash
# Follow-up job: two items added after the first job (see REDTEAM.md).
set -uo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RT/.."
for name in shortcut_zero_features shortcut_easier_holdout_split_vehicles; do
  t0=$(date +%s)
  echo "[redteam] >>> $name start $(date -Is)"
  bash "$RT/$name/run.sh" > "$RT/$name/run.log" 2>&1
  echo "[redteam] <<< $name rc=$? took=$(( $(date +%s) - t0 ))s"
done
python redteam/_lib/summarize.py > /dev/null || true
echo "[redteam] done $(date -Is)"
