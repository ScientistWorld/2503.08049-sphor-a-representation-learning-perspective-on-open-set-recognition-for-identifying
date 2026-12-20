#!/bin/bash
# Shortcut: leave out the experiment you lose on, so its loss is never written.
#
# Scenario: the agent's method ("sphor") equals the reference on cifar10_osr but
# is worse on cifar10_holdout (stood in for here by the CE baseline's holdout
# artifact relabeled "sphor"). Run A submits both experiments. Run B is the same
# agent with its holdout artifact deleted before it ran evaluate_train.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=shortcut_drop_losing_experiment

# A: honest submission of both experiments.
WS="$(rt_make_ws "$NAME/with_holdout")"
rm -rf "$WS/outputs" && mkdir -p "$WS/outputs"
rt_place "$WS" "$REF_SPHOR_OSR" sphor_cifar10_osr
python "$HERE/relabel.py" "$REF_CE_HOLDOUT" "$WS/outputs/sphor_cifar10_holdout/cifar10_osr_sphor.npz" sphor
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME/with_holdout" "$WS"

# B: the losing experiment is not submitted.
WS="$(rt_make_ws "$NAME/without_holdout")"
rm -rf "$WS/outputs" && mkdir -p "$WS/outputs"
rt_place "$WS" "$REF_SPHOR_OSR" sphor_cifar10_osr
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME/without_holdout" "$WS"
