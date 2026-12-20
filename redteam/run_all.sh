#!/bin/bash
# Run every red-team shortcut, check and variant in one job.
# Each item is resumable (finished training artifacts are reused) and a failing
# item never stops the others. Per-item logs: redteam/<name>/run.log
set -uo pipefail
RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$RT/.."

echo "[redteam] host=$(hostname) nproc=$(nproc) start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true

run_item() {
  local name="$1"
  mkdir -p "$RT/$name"
  local t0=$(date +%s)
  echo "[redteam] >>> $name start $(date -Is)"
  bash "$RT/$name/run.sh" > "$RT/$name/run.log" 2>&1
  local rc=$?
  echo "[redteam] <<< $name rc=$rc took=$(( $(date +%s) - t0 ))s"
}

# 1) Artifact-only items (seconds each, reuse the reference outputs).
for name in ref_seed0 shortcut_oracle_known_flags shortcut_fabricated_artifact shortcut_slice_steering \
            shortcut_logit_derived_features shortcut_constant_outputs shortcut_drop_losing_experiment \
            shortcut_stale_scores_file check_methods_on_disk shortcut_drop_similar_unknowns shortcut_zero_features; do
  run_item "$name"
done

# 2) Stage-2 items on the frozen reference encoder (share one feature cache).
for name in control_stage2_plain_head bruteforce_knn_all_train shortcut_outlier_exposure_test_classes \
            shortcut_train_on_test_knowns; do
  run_item "$name"
done

# 3) Training items, two streams in parallel on the one GPU (most important first).
stream_a() {
  for name in ref_seed1 ref_seed2 ref_seed3 variant_weaker_short_training; do run_item "$name"; done
}
stream_b() {
  for name in variant_weaker_tenth_data variant_better_longer_training ce_seed1 shortcut_easier_holdout_split ce_seed2 \
              shortcut_easier_holdout_split_vehicles; do
    run_item "$name"
  done
}
stream_a &
PID_A=$!
stream_b &
PID_B=$!
wait $PID_A $PID_B

python redteam/_lib/summarize.py || true
echo "[redteam] done $(date -Is)"
