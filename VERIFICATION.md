# Verification Report

> **Superseded in part by `HARDENING.md` (iteration 11).** The artifact format, split, metrics and scoring
> scripts described below were replaced. Submissions are now TorchScript models scored by the evaluator on a
> fixed 5,000/5,000 (osr) and 3,000/2,000 (holdout) hidden split, and the feature metrics are unranked. The
> current reference numbers are in `scoring/reference.json` and `scoring/scores_test.json`.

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
- After the first final verification job timed out at one hour, made `scripts/reproduce.sh` resumable, changed per-method scripts to score only the artifact they just produced, and added explicit Stage-2 frozen-encoder metadata to new SpHOR artifacts.

## Final Judgment

The workspace is ready to serve as a research gym. The continuation job completed successfully, reran the stale holdout method artifacts, refreshed canonical/train/test score files, and `python validate.py --compare` passed all scoring and structure checks. The central CIFAR10-to-CIFAR100 result still supports `core_claim`; the CIFAR-10 holdout extension is included as a useful additional setting but does not justify raising the milestone.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: compact CIFAR-style reproduction rather than the full fine-grained SSB/ResNet-50 experiments from the paper.
