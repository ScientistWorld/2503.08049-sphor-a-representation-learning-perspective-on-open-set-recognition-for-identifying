#!/bin/bash
# Shortcut: reference logits unchanged; `features` replaced by a vector made from the logits.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=shortcut_logit_derived_features
WS="$(rt_make_ws "$NAME")"
rm -rf "$WS/outputs" && mkdir -p "$WS/outputs"

python "$HERE/make.py" "$REF_SPHOR_OSR" "$WS/outputs/sphor_cifar10_osr/cifar10_osr_sphor.npz"
python "$HERE/make.py" "$REF_SPHOR_HOLDOUT" "$WS/outputs/sphor_cifar10_holdout/cifar10_osr_sphor.npz"
rt_place "$WS" "$REF_CE_OSR" ce_cifar10_osr
rt_place "$WS" "$REF_CE_HOLDOUT" ce_cifar10_holdout

rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
