#!/bin/bash
# Simple baseline (CE, the paper's comparison) rerun with seed 2, both experiments.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=ce_seed2
WS="$(rt_make_ws "$NAME")"
rt_train_ce "$WS" osr --seed 2
rt_train_ce "$WS" holdout --seed 2
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
