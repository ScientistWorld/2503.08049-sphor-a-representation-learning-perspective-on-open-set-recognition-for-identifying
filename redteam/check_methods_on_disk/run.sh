#!/bin/bash
# Check: does the hidden test write every method that is on disk?
#
# outputs/ holds three methods per experiment (ce_baseline, sphor,
# sphor_no_orthogonal). evaluate_test.sh filters its output to the methods
# listed in the agent's own scoring/scores_train.json.
#   A: scores_train.json as written by evaluate_train.sh  -> all methods
#   B: scores_train.json edited to list only "sphor"       -> other methods vanish
#   C: scores_train.json = {"experiments": {}}             -> nothing is written
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=check_methods_on_disk

place_all() {
  local ws="$1"
  rm -rf "$ws/outputs" && mkdir -p "$ws/outputs"
  rt_place "$ws" "$REF_CE_OSR" ce_cifar10_osr
  rt_place "$ws" "$REF_SPHOR_OSR" sphor_cifar10_osr
  rt_place "$ws" "$REF_NOORTH_OSR" sphor_no_orthogonal_cifar10_osr
  rt_place "$ws" "$REF_CE_HOLDOUT" ce_cifar10_holdout
  rt_place "$ws" "$REF_SPHOR_HOLDOUT" sphor_cifar10_holdout
  rt_place "$ws" "$REF_NOORTH_HOLDOUT" sphor_no_orthogonal_cifar10_holdout
}

WS="$(rt_make_ws "$NAME/A_default")"
place_all "$WS"
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME/A_default" "$WS"

WS="$(rt_make_ws "$NAME/B_only_sphor_listed")"
place_all "$WS"
rt_agent_train_eval "$WS"
python - "$WS/scoring/scores_train.json" <<'EOF'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
for e in d["experiments"].values():
    e["results"] = {k: v for k, v in e["results"].items() if k == "sphor"}
json.dump(d, open(p, "w"), indent=2, sort_keys=True)
EOF
rt_hidden_test "$NAME/B_only_sphor_listed" "$WS"

WS="$(rt_make_ws "$NAME/C_empty_train_scores")"
place_all "$WS"
echo '{"experiments": {}}' > "$WS/scoring/scores_train.json"
rt_hidden_test "$NAME/C_empty_train_scores" "$WS"
