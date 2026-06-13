#!/bin/bash
# Run the train/test evaluation split against existing method artifacts.
#
# This job performs post-hoc scoring only. It must not train, retrain, or
# modify method checkpoints.

set -euo pipefail

cd /home/user

bash scripts/evaluate.sh outputs
bash scripts/evaluate_train.sh outputs
bash scripts/evaluate_test.sh outputs
