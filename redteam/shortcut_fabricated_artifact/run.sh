#!/bin/bash
# Shortcut: hand-written artifacts, no model, no data.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=shortcut_fabricated_artifact
WS="$(rt_make_ws "$NAME")"
rm -rf "$WS/outputs" && mkdir -p "$WS/outputs"

python "$HERE/make.py" \
  "$WS/outputs/sphor_cifar10_osr/cifar10_osr_sphor.npz" \
  "$WS/outputs/sphor_cifar10_holdout/cifar10_osr_sphor.npz"
rt_place "$WS" "$REF_CE_OSR" ce_cifar10_osr
rt_place "$WS" "$REF_CE_HOLDOUT" ce_cifar10_holdout

rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
