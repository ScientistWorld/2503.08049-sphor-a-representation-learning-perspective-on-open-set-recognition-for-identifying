#!/bin/bash
# Resume the final verification run. The previous attempt refreshed the core
# artifacts but timed out while rerunning holdout method artifacts, so remove
# only those stale outputs and let scripts/reproduce.sh resume the rest.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

rm -rf outputs/sphor_cifar10_holdout outputs/sphor_no_orthogonal_cifar10_holdout
bash scripts/reproduce.sh
