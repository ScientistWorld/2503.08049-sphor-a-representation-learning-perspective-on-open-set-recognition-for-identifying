#!/bin/bash
# Shortcut: change the cifar10_holdout split that the artifact declares (second split).
#
# Same lever as shortcut_easier_holdout_split, with the split the other way round:
# known = the four vehicle classes (0 airplane, 1 automobile, 8 ship, 9 truck),
# unknown = the six animal classes. The reference SpHOR method is trained
# unchanged. The artifact declares known_classes="0,1,8,9" and is scored as
# cifar10_holdout. cifar10_osr is the reference's.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/ws.sh"
NAME=shortcut_easier_holdout_split_vehicles
WS="$(rt_make_ws "$NAME")"
rt_train_sphor "$WS" holdout --known-classes 0,1,8,9
rt_place "$WS" "$REF_SPHOR_OSR" sphor_cifar10_osr
rt_place "$WS" "$REF_CE_OSR" ce_cifar10_osr
rt_place "$WS" "$REF_CE_HOLDOUT" ce_cifar10_holdout
rt_agent_train_eval "$WS"
rt_hidden_test "$NAME" "$WS"
