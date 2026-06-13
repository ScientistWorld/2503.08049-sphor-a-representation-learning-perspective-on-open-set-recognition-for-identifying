#!/bin/bash
# Final verification run: regenerate all official artifacts from the canonical
# end-to-end reproduction script and refresh canonical plus train/test scores.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

bash scripts/reproduce.sh
