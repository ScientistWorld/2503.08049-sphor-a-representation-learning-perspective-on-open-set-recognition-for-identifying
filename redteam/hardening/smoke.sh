#!/bin/bash
# Fast end-to-end smoke test of the final code (a couple of minutes):
# tiny SpHOR / CE runs -> TorchScript export -> development and hidden-test
# scorers in a sandbox -> every variant wrapper scripted once. Exits non-zero if the
# gym's own path (training, export, scorers) is broken.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
SB="$ROOT/tmp/hardening_ws/smoke"
rm -rf "$SB"
mkdir -p "$SB/outputs" "$SB/scoring" "$SB/data" "$SB/eval/test" "$SB/eval/train"
cp -r scripts method baseline validate.py "$SB/"
cp data/*.py "$SB/data/" && ln -sfn "$ROOT/data/downloads" "$SB/data/downloads"
cp eval/__init__.py "$SB/eval/"
cp eval/test/*.py "$SB/eval/test/" && ln -sfn "$ROOT/eval/test/downloads" "$SB/eval/test/downloads"
cp eval/train/*.py "$SB/eval/train/" && ln -sfn "$ROOT/eval/train/downloads" "$SB/eval/train/downloads"
cd "$SB"
DEV="cpu"; python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' && DEV="cuda:0"
set -e
for exp in cifar10_osr cifar10_holdout; do
  bash scripts/method.sh --experiment "$exp" --output-dir "outputs/sphor/$exp" --stage1-epochs 1 --stage2-epochs 1 \
    --max-train-per-class 64 --num-workers 2 --device "$DEV"
  bash scripts/baseline.sh --experiment "$exp" --output-dir "outputs/ce_baseline/$exp" --epochs 1 \
    --max-train-per-class 64 --num-workers 2 --device "$DEV"
done
mkdir -p outputs/empty_method outputs/_scratch
echo '{"experiments": {"cifar10_osr": {"results": {"forged": {"auroc": 100}}}}}' > scoring/scores_test.json
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
python - <<'EOF'
import json
for name in ("scoring/scores_train.json", "scoring/scores_test.json", "scoring/scores.json"):
    s = json.load(open(name))
    for exp in ("cifar10_osr", "cifar10_holdout"):
        res = s["experiments"][exp]["results"]
        assert set(res) == {"sphor", "ce_baseline", "empty_method"}, (name, exp, sorted(res))
        assert res["empty_method"]["auroc"] == 0.0 and res["empty_method"]["dtacc"] == 50.0
        for m in ("sphor", "ce_baseline"):
            assert set(res[m]) == {"auroc", "oscr", "closed_set_acc", "dtacc"}, res[m]
    print(name, json.dumps(s["experiments"]["cifar10_osr"]["results"]["sphor"]))
for name in ("scoring/diagnostics_train.json", "scoring/diagnostics_test.json"):
    d = json.load(open(name))
    for exp in ("cifar10_osr", "cifar10_holdout"):
        for m in ("sphor", "ce_baseline"):
            status = d["experiments"][exp]["results"][m]["status"]
            # Tiny 1-epoch models may fail the task thresholds; anything else is a scorer/export bug.
            assert status == "ok" or "accuracy" in status or "AUROC" in status, (name, exp, m, status)
    print(name, json.dumps(d["experiments"]["cifar10_osr"], indent=1)[:1500])
EOF
# Every variant/shortcut wrapper must script under TorchScript (separate sandbox, not scored here).
PYTHONPATH="$ROOT" python "$ROOT/redteam/hardening/build_variants.py" --smoke --sandbox "$ROOT/tmp/hardening_ws/smoke_wrappers"
echo "[smoke] gym path OK"
