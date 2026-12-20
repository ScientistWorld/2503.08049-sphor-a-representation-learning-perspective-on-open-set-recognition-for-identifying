#!/bin/bash
# Weaker variant: the same SpHOR method and epochs, trained on 10% of the training images (500 per class).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=variant_weaker_tenth_data
WS="$(rt_make_ws "$NAME")"
rt_train_sphor "$WS" osr --max-train-per-class 500
rt_train_sphor "$WS" holdout --max-train-per-class 500
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
