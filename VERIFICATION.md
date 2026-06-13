# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim`. The claim is justified: the implemented method contains the paper's actual two-stage SpHOR computation, and the reproduced CIFAR10-to-CIFAR100 result shows the proposed method improving AUROC, OSCR, closed-set accuracy, and feature-separation metrics over the CE baseline.

## Issues Found

- Minor: `scripts/run.sh` refreshed only `scores_train.json` and `scores_test.json`, leaving the canonical `scoring/scores.json` potentially stale after a submitted scoring job.
- Minor: public guidance files leaked method-specific wording about the paper's internal regularizer and representation recipe.
- Minor: `data/__init__.py` named the paper method in a data package visible to from-scratch agents.
- High: generated scheduler logs, trajectory files, and CUDA cache files were tracked in git.
- Medium: shell scripts assumed the workspace was mounted at `/home/user`, reducing portability.
- Medium: the final job script did not regenerate every official artifact represented in `scores.json` from a clean-output perspective.
- Low: split-score artifacts existed, but `scoring/TARGETS.md` did not mention `scores_train.json` or `scores_test.json`.

## Fixes Applied

- Updated `scripts/run.sh` to call `scripts/evaluate.sh outputs` before train/test slice evaluation.
- Reworded `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md` so they describe the problem, scoring targets, and allowed research scope without revealing method internals.
- Reworded `data/__init__.py` to identify the package as open-set recognition gym data loaders.
- Verified CIFAR-10 and CIFAR-100 download URLs with `curl -I -L --max-time 15`; both resolve to HTTP 200 archives.
- Removed generated scheduler logs, trajectory files, and CUDA cache files from git tracking and added ignore coverage for `jobs/` and `.nv/`.
- Updated all shell scripts to resolve the workspace root relative to `scripts/` instead of hard-coding `/home/user`.
- Updated `scripts/reproduce.sh` to evaluate only the six official artifact directories and to refresh canonical, train-slice, and test-slice score files.
- Updated `scripts/run.sh` to call `scripts/reproduce.sh` for the final end-to-end verification job.
- Updated `DESIGN_NOTES.md` and `scoring/TARGETS.md` to reflect the current split-score design.

## Final Judgment

The workspace is close to ready, but final sign-off is pending the submitted end-to-end verification job because the current score files predate the Stage 2 frozen-encoder fix. If that job preserves the `cifar10_osr` improvement over the CE baseline, the `core_claim` milestone remains justified.

- Milestone: core_claim
- Ready for gym use: partial
- Confidence: medium
- Key limitation: compact CIFAR-style reproduction rather than the full fine-grained SSB/ResNet-50 experiments from the paper.
