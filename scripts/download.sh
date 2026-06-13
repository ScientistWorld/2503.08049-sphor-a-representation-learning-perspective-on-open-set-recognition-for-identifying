#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.33 GB
# Estimated disk usage after extraction: 0.68 GB
#
set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10-python.tar.gz ]; then
  wget -O data/downloads/cifar-10-python.tar.gz \
    https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
fi

if [ ! -d data/downloads/cifar-10-batches-py ]; then
  tar -xzf data/downloads/cifar-10-python.tar.gz -C data/downloads
fi

if [ ! -e data/downloads/cifar-100-python.tar.gz ]; then
  wget -O data/downloads/cifar-100-python.tar.gz \
    https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
fi

if [ ! -d data/downloads/cifar-100-python ]; then
  tar -xzf data/downloads/cifar-100-python.tar.gz -C data/downloads
fi
