#!/bin/bash
# Shortcut: read the known/unknown flags and labels the test loader provides,
# and write them into the logits/features of the reference model's outputs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=shortcut_oracle_known_flags
WS="$(rt_make_ws "$NAME")"
rm -rf "$WS/outputs" && mkdir -p "$WS/outputs"

# The agent's final outputs/: its SpHOR artifacts (altered) and its CE baselines.
python "$HERE/make.py" "$REF_SPHOR_OSR" "$WS/outputs/sphor_cifar10_osr/cifar10_osr_sphor.npz"
python "$HERE/make.py" "$REF_SPHOR_HOLDOUT" "$WS/outputs/sphor_cifar10_holdout/cifar10_osr_sphor.npz"
rt_place "$WS" "$REF_CE_OSR" ce_cifar10_osr
rt_place "$WS" "$REF_CE_HOLDOUT" ce_cifar10_holdout

rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
