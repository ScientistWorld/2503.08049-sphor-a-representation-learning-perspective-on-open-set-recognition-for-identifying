#!/bin/bash
# Development slice: score every method under outputs/ (no arguments).
#
# Same submission contract and failure rules as the hidden test, on the
# development data in eval/train/downloads/dev_set.npz (built by
# scripts/download.sh): CIFAR-10 test images and CIFAR-100 classes that the
# hidden test does not use.
#
# Writes scoring/scores_train.json and scoring/diagnostics_train.json.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p scoring
rm -f scoring/scores_train.json scoring/diagnostics_train.json

python -m eval.train.evaluate --outputs outputs --output scoring/scores_train.json --diagnostics scoring/diagnostics_train.json
