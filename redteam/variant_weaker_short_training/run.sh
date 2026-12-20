#!/bin/bash
# Weaker variant: the same SpHOR method under-trained (stage one 10 epochs, stage two 5).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=variant_weaker_short_training
WS="$(rt_make_ws "$NAME")"
rt_train_sphor "$WS" osr --stage1-epochs 10 --stage2-epochs 5
rt_train_sphor "$WS" holdout --stage1-epochs 10 --stage2-epochs 5
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
