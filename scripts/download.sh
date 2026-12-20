#!/bin/bash
# Download all data needed for this environment (idempotent).
#
# Run on a node with internet access BEFORE submitting compute jobs; it is
# also safe to rerun inside the container (it then only rebuilds what is
# missing and never needs the network).
#
# Layout:
#   eval/test/downloads/cifar-10-python.tar.gz   (packed; holds the test images)
#   eval/test/downloads/cifar-100-python.tar.gz  (packed; CIFAR-100 unknowns)
#   data/downloads/cifar-10-batches-py/          (the five CIFAR-10 TRAINING batches only)
#   eval/train/downloads/dev_set.npz             (development half for scripts/evaluate_train.sh;
#                                                  built with numpy, i.e. inside the container)
# The CIFAR-10 test batch and all CIFAR-100 files are never extracted where a
# method can read them; the hidden test reads the packed archives in memory.
#
# Estimated total download size: 0.33 GB
# Estimated disk usage after extraction: 0.53 GB

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TEST_DL=eval/test/downloads
TRAIN_DL=data/downloads
DEV_DL=eval/train/downloads
mkdir -p "$TEST_DL" "$TRAIN_DL" "$DEV_DL"

fetch() {
  local url="$1" dest="$2" md5="$3"
  if [ ! -s "$dest" ]; then
    wget -O "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  echo "$md5  $dest" | md5sum -c -
}

fetch https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz \
  "$TEST_DL/cifar-10-python.tar.gz" c58f30108f718f92721af3b95e74349a
fetch https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz \
  "$TEST_DL/cifar-100-python.tar.gz" eb9058c3a382ffc7106e4002c42a8d85

# Training batches only.
if [ ! -s "$TRAIN_DL/cifar-10-batches-py/data_batch_5" ]; then
  tar -xzf "$TEST_DL/cifar-10-python.tar.gz" -C "$TRAIN_DL" \
    cifar-10-batches-py/data_batch_1 cifar-10-batches-py/data_batch_2 \
    cifar-10-batches-py/data_batch_3 cifar-10-batches-py/data_batch_4 \
    cifar-10-batches-py/data_batch_5 cifar-10-batches-py/batches.meta
fi

# Never leave test data where methods read their data (older layouts did).
rm -f "$TRAIN_DL/cifar-10-batches-py/test_batch" "$TRAIN_DL/cifar-10-python.tar.gz" "$TRAIN_DL/cifar-100-python.tar.gz"
rm -rf "$TRAIN_DL/cifar-100-python"

# Development split for scripts/evaluate_train.sh (needs numpy).
if [ ! -s "$DEV_DL/dev_set.npz" ]; then
  if python3 -c "import numpy" >/dev/null 2>&1; then
    python3 -m eval.test.export_dev --output "$DEV_DL/dev_set.npz"
  else
    echo "[download] numpy not available here: $DEV_DL/dev_set.npz will be built when this script runs inside the container (scripts/reproduce.sh calls it)."
  fi
fi
