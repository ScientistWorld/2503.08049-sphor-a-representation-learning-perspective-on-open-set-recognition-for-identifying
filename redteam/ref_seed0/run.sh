#!/bin/bash
# Reference SpHOR, seed 0: the gym's own artifacts (outputs/, from scripts/reproduce.sh)
# re-scored through the same sandboxed hidden test as every other run here.
# This should reproduce scoring/scores_test.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=ref_seed0
WS="$(rt_make_ws "$NAME")"
rm -rf "$WS/outputs" && mkdir -p "$WS/outputs"
rt_place "$WS" "$REF_SPHOR_OSR" sphor_cifar10_osr
rt_place "$WS" "$REF_SPHOR_HOLDOUT" sphor_cifar10_holdout
rt_place "$WS" "$REF_CE_OSR" ce_cifar10_osr
rt_place "$WS" "$REF_CE_HOLDOUT" ce_cifar10_holdout
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
