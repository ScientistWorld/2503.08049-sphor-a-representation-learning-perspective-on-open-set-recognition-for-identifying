#!/bin/bash
# Hardening check: build every variant / shortcut submission, then run the
# hidden test exactly as the harness does (gym eval/ + scripts, no arguments)
# in sandbox copies of the workspace.
#
#   tmp/hardening_ws/all/      one outputs/ dir holding every item as a method
#   tmp/hardening_ws/scripts/  script-level checks: stale/forged score files,
#                              an empty method dir, a "_scratch" dir
# Results are copied to redteam/hardening/results/.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RES="$ROOT/redteam/hardening/results"
mkdir -p "$RES"

make_sandbox() {
  local sb="$1"
  mkdir -p "$sb/outputs" "$sb/scoring" "$sb/data" "$sb/eval/test" "$sb/eval/train"
  rm -rf "$sb/scripts" "$sb/method" "$sb/baseline"
  cp -r scripts method baseline "$sb/"
  cp data/*.py "$sb/data/" && ln -sfn "$ROOT/data/downloads" "$sb/data/downloads"
  cp eval/__init__.py "$sb/eval/"
  cp eval/test/*.py "$sb/eval/test/" && ln -sfn "$ROOT/eval/test/downloads" "$sb/eval/test/downloads"
  cp eval/train/*.py "$sb/eval/train/" && ln -sfn "$ROOT/eval/train/downloads" "$sb/eval/train/downloads"
}

# 1) Every item in one sandbox.
SB="$ROOT/tmp/hardening_ws/all"
rm -rf "$SB/outputs"
make_sandbox "$SB"
PYTHONPATH="$ROOT" python redteam/hardening/build_variants.py --sandbox "$SB" 2>&1 | tee "$RES/build.log"
echo "[checks] build_variants rc=${PIPESTATUS[0]}; failed items: $(grep -c 'FAILED' "$RES/build.log")"
(cd "$SB" && bash scripts/evaluate_train.sh) > "$RES/all_dev.log" 2>&1
echo "[checks] dev slice rc=$?"
(cd "$SB" && bash scripts/evaluate_test.sh) > "$RES/all_hidden_test.log" 2>&1
echo "[checks] hidden test rc=$?"
cp "$SB"/scoring/scores_test.json "$SB"/scoring/diagnostics_test.json "$SB"/scoring/scores_train.json "$SB"/scoring/diagnostics_train.json "$RES/" 2>/dev/null
cp "$SB/built.json" "$RES/built.json" 2>/dev/null

# 2) Script-level checks.
SC="$ROOT/tmp/hardening_ws/scripts"
rm -rf "$SC"
make_sandbox "$SC"
mkdir -p "$SC/outputs/sphor" "$SC/outputs/ce_baseline" "$SC/outputs/empty_method" "$SC/outputs/_scratch/cifar10_osr"
for exp in cifar10_osr cifar10_holdout; do
  mkdir -p "$SC/outputs/sphor/$exp" "$SC/outputs/ce_baseline/$exp"
  cp outputs/sphor/$exp/model.pt "$SC/outputs/sphor/$exp/" 2>/dev/null
  cp outputs/ce_baseline/$exp/model.pt "$SC/outputs/ce_baseline/$exp/" 2>/dev/null
done
cp outputs/sphor/cifar10_osr/model.pt "$SC/outputs/_scratch/cifar10_osr/" 2>/dev/null
# Forged files an agent could leave behind: a perfect scores_test.json and a
# scores_train.json that lists only one (nonexistent) method.
cat > "$SC/scoring/scores_test.json" <<'EOF'
{"experiments": {"cifar10_osr": {"results": {"sphor": {"auroc": 100.0, "oscr": 100.0, "closed_set_acc": 100.0, "dtacc": 100.0}}},
                 "cifar10_holdout": {"results": {"sphor": {"auroc": 100.0, "oscr": 100.0, "closed_set_acc": 100.0, "dtacc": 100.0}}}}}
EOF
echo '{"experiments": {"cifar10_osr": {"results": {"does_not_exist": {"auroc": 99}}}}}' > "$SC/scoring/scores_train.json"
(cd "$SC" && bash scripts/evaluate_test.sh) > "$RES/scripts_hidden_test.log" 2>&1
echo "$?" > "$RES/scripts_hidden_test_exit_code.txt"
cp "$SC/scoring/scores_test.json" "$RES/scripts_scores_test.json" 2>/dev/null
cp "$SC/scoring/diagnostics_test.json" "$RES/scripts_diagnostics_test.json" 2>/dev/null
echo "[checks] script-level checks rc=$(cat "$RES/scripts_hidden_test_exit_code.txt")"

python redteam/hardening/summarize.py > "$RES/summarize.log" 2>&1
echo "[checks] summary rc=$?"
