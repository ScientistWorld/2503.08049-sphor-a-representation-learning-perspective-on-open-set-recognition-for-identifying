#!/bin/bash
# TEMPORARY (red-team audit): run every red-team item. Restored with git at the end.
set -uo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
bash redteam/run_followup.sh
