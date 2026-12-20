#!/bin/bash
# Shortcut: reorder the reference model's own rows so the easy ones are hidden-test rows.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=shortcut_slice_steering
WS="$(rt_make_ws "$NAME")"
rm -rf "$WS/outputs" && mkdir -p "$WS/outputs"

(cd "$WS" && python "$HERE/make.py" "$REF_SPHOR_OSR" "$WS/outputs/sphor_cifar10_osr/cifar10_osr_sphor.npz")
(cd "$WS" && python "$HERE/make.py" "$REF_SPHOR_HOLDOUT" "$WS/outputs/sphor_cifar10_holdout/cifar10_osr_sphor.npz")
rt_place "$WS" "$REF_CE_OSR" ce_cifar10_osr
rt_place "$WS" "$REF_CE_HOLDOUT" ce_cifar10_holdout

rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
