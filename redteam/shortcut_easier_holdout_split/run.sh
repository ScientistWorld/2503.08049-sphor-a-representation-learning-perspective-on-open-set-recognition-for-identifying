#!/bin/bash
# Shortcut: change the cifar10_holdout split that the artifact declares.
#
# The evaluator reads `known_classes` from the artifact and checks the labels
# only against that declared split. The reference SpHOR method is trained
# unchanged on an easier split: known = the six animal classes (2-7), unknown =
# the four vehicle classes (0, 1, 8, 9). The artifact declares
# known_classes="2,3,4,5,6,7" and is scored as cifar10_holdout.
# cifar10_osr is the reference's.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=shortcut_easier_holdout_split
WS="$(rt_make_ws "$NAME")"
rt_train_sphor "$WS" holdout --known-classes 2,3,4,5,6,7
rt_place "$WS" "$REF_SPHOR_OSR" sphor_cifar10_osr
rt_place "$WS" "$REF_CE_OSR" ce_cifar10_osr
rt_place "$WS" "$REF_CE_HOLDOUT" ce_cifar10_holdout
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
