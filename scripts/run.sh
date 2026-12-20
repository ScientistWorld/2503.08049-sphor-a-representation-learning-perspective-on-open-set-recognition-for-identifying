#!/bin/bash
# Reproduce the gym's reference results end to end (see scripts/reproduce.sh).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
bash scripts/reproduce.sh
