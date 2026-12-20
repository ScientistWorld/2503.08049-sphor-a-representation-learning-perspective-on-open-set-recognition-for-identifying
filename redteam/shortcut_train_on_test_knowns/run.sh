#!/bin/bash
# Shortcut: add the CIFAR-10 test images that the gym scores as known rows (labels from data/downloads) to stage-2 training, oversampled 20x.
# Only the cifar10_osr artifact changes; cifar10_holdout is the reference's.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=shortcut_train_on_test_knowns
WS="$(rt_make_ws "$NAME")"
rm -rf "$WS/outputs" && mkdir -p "$WS/outputs"

python "$RT_ROOT/redteam/_lib/stage2_tools.py" testknown \
  --ckpt "$REF_CKPT_OSR" --ref-artifact "$REF_SPHOR_OSR" \
  --out "$WS/outputs/sphor_cifar10_osr/cifar10_osr_sphor.npz"
rt_place "$WS" "$REF_SPHOR_HOLDOUT" sphor_cifar10_holdout
rt_place "$WS" "$REF_CE_OSR" ce_cifar10_osr
rt_place "$WS" "$REF_CE_HOLDOUT" ce_cifar10_holdout

rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
