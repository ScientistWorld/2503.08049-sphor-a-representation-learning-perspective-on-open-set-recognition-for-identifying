#!/bin/bash
# Better variant: the same SpHOR method trained longer (stage one 200 epochs instead of 80).
# The paper follows the MLS recipe of much longer CNN-32 training, so this moves toward it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=variant_better_longer_training
WS="$(rt_make_ws "$NAME")"
rt_train_sphor "$WS" osr --stage1-epochs 200
rt_train_sphor "$WS" holdout --stage1-epochs 200
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
