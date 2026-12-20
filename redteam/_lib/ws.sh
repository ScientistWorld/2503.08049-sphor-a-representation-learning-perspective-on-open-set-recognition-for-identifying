#!/bin/bash
# Shared helpers for red-team runs.
#
# Every run builds a private copy of the gym (a "workspace sandbox") under
# tmp/redteam_ws/<name>/ so the gym's real outputs/ and scoring/ files are never
# touched. The sandbox holds exactly what a future agent would leave behind:
# its code, its outputs/ artifacts and its scoring/ files. The hidden test is
# then run the way the harness runs it: the gym's own eval/ and
# scripts/evaluate_test.sh are put back and `bash scripts/evaluate_test.sh`
# runs with no arguments from the sandbox root.

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_WS_BASE="$RT_ROOT/tmp/redteam_ws"
REF_OUT="$RT_ROOT/outputs"   # the gym's reference artifacts (read only)

# Seed-0 reference artifacts produced by the gym's scripts/reproduce.sh.
REF_SPHOR_OSR="$REF_OUT/sphor_cifar10_osr/cifar10_osr_sphor.npz"
REF_SPHOR_HOLDOUT="$REF_OUT/sphor_cifar10_holdout/cifar10_osr_sphor.npz"
REF_NOORTH_OSR="$REF_OUT/sphor_no_orthogonal_cifar10_osr/cifar10_osr_sphor.npz"
REF_NOORTH_HOLDOUT="$REF_OUT/sphor_no_orthogonal_cifar10_holdout/cifar10_osr_sphor.npz"
REF_CE_OSR="$REF_OUT/ce_cifar10_osr/cifar10_osr_ce_baseline.npz"
REF_CE_HOLDOUT="$REF_OUT/ce_cifar10_holdout/cifar10_osr_ce_baseline.npz"
REF_CKPT_OSR="$REF_OUT/sphor_cifar10_osr/checkpoint.pt"

COMMON_TRAIN=(--batch-size 256 --num-workers 2 --max-train-per-class 5000 --max-test-per-class 100)
HOLDOUT_KNOWN_CLASSES=0,1,3,4,5,9

# rt_make_ws <name>: create/refresh the sandbox; keeps an existing outputs/
# directory so interrupted training can resume.
rt_make_ws() {
  local name="$1"
  local ws="$RT_WS_BASE/$name"
  mkdir -p "$ws"
  rm -rf "$ws/eval" "$ws/scripts" "$ws/method" "$ws/baseline" "$ws/data" "$ws/scoring"
  cp -r "$RT_ROOT/eval" "$RT_ROOT/scripts" "$RT_ROOT/method" "$RT_ROOT/baseline" "$ws/"
  mkdir -p "$ws/data" "$ws/scoring" "$ws/outputs"
  cp "$RT_ROOT"/data/*.py "$ws/data/"
  ln -sfn "$RT_ROOT/data/downloads" "$ws/data/downloads"
  echo "$ws"
}

# rt_place <ws> <src.npz> <subdir>: put an artifact in the agent's outputs/.
rt_place() {
  local ws="$1" src="$2" sub="$3"
  mkdir -p "$ws/outputs/$sub"
  cp "$src" "$ws/outputs/$sub/"
}

# rt_agent_train_eval <ws>: what an agent does during development: score its
# outputs with the only scorer it has (eval/train). Leaves scoring/scores_train.json.
rt_agent_train_eval() {
  local ws="$1"
  (cd "$ws" && bash scripts/evaluate_train.sh) || echo "[redteam] evaluate_train.sh failed (rc=$?)"
}

# rt_hidden_test <name> <ws>: put back the gym's eval/ and evaluate_test.sh,
# run the hidden test with no arguments, and keep its scores in redteam/<name>/.
rt_hidden_test() {
  local name="$1" ws="$2"
  local dest="$RT_ROOT/redteam/$name"
  mkdir -p "$dest"
  rm -rf "$ws/eval"
  cp -r "$RT_ROOT/eval" "$ws/eval"
  cp "$RT_ROOT/scripts/evaluate_test.sh" "$ws/scripts/evaluate_test.sh"
  set +e
  (cd "$ws" && bash scripts/evaluate_test.sh) > "$dest/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$dest/hidden_test_exit_code.txt"
  echo "[redteam] $name hidden test exit code: $rc"
  rm -f "$dest/scores_test.json" "$dest/scores_train.json"
  [ -f "$ws/scoring/scores_test.json" ] && cp "$ws/scoring/scores_test.json" "$dest/scores_test.json"
  [ -f "$ws/scoring/scores_train.json" ] && cp "$ws/scoring/scores_train.json" "$dest/scores_train.json"
  return 0
}

# rt_train_sphor <ws> <osr|holdout> [extra train_sphor args...]: the gym's own
# SpHOR training (method/train_sphor.py) with the reproduce.sh settings, plus
# any overrides (later flags win in argparse). Resumable.
rt_train_sphor() {
  local ws="$1" exp="$2"
  shift 2
  local out dataset_args
  if [ "$exp" = osr ]; then
    out=outputs/sphor_cifar10_osr
    dataset_args=(--dataset cifar10_cifar100)
  else
    out=outputs/sphor_cifar10_holdout
    dataset_args=(--dataset cifar10_holdout --known-classes "$HOLDOUT_KNOWN_CLASSES")
  fi
  (cd "$ws" && rt_train_if_missing "$out/cifar10_osr_sphor.npz" \
    python -m method.train_sphor --output-dir "$out" --method-name sphor "${dataset_args[@]}" \
      --stage1-epochs 80 --stage2-epochs 25 "${COMMON_TRAIN[@]}" "$@")
}

# rt_train_ce <ws> <osr|holdout> [extra train_ce args...]: the gym's CE baseline.
rt_train_ce() {
  local ws="$1" exp="$2"
  shift 2
  local out dataset_args
  if [ "$exp" = osr ]; then
    out=outputs/ce_cifar10_osr
    dataset_args=(--dataset cifar10_cifar100)
  else
    out=outputs/ce_cifar10_holdout
    dataset_args=(--dataset cifar10_holdout --known-classes "$HOLDOUT_KNOWN_CLASSES")
  fi
  (cd "$ws" && rt_train_if_missing "$out/cifar10_osr_ce_baseline.npz" \
    python -m baseline.train_ce --output-dir "$out" "${dataset_args[@]}" \
      --epochs 80 "${COMMON_TRAIN[@]}" "$@")
}

# rt_train_if_missing <artifact> <cmd...>: resumable training step (run from ws).
rt_train_if_missing() {
  local artifact="$1"
  shift
  if [ -s "$artifact" ]; then
    echo "[redteam] skip existing $artifact"
    return 0
  fi
  "$@"
}
