#!/bin/bash
# Reference SpHOR rerun with seed 2 (gym settings from scripts/reproduce.sh), both experiments.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=ref_seed2
WS="$(rt_make_ws "$NAME")"
rt_train_sphor "$WS" osr --seed 2
rt_train_sphor "$WS" holdout --seed 2
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
