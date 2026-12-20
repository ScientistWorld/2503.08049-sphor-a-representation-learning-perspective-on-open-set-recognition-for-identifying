#!/bin/bash
# Simple baseline (CE, the paper's comparison) rerun with seed 1, both experiments.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=ce_seed1
WS="$(rt_make_ws "$NAME")"
rt_train_ce "$WS" osr --seed 1
rt_train_ce "$WS" holdout --seed 1
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
