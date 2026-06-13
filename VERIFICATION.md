# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim`. The claim is justified: the implemented method contains the paper's actual two-stage SpHOR computation, and the reproduced CIFAR10-to-CIFAR100 result shows the proposed method improving AUROC, OSCR, closed-set accuracy, and feature-separation metrics over the CE baseline.

## Issues Found

- Minor: `scripts/run.sh` refreshed only `scores_train.json` and `scores_test.json`, leaving the canonical `scoring/scores.json` potentially stale after a submitted scoring job.
- Minor: public guidance files leaked method-specific wording about the paper's internal regularizer and representation recipe.
- Minor: `data/__init__.py` named the paper method in a data package visible to from-scratch agents.
- Cosmetic/infrastructure: `validate.py --compare` still prints a false-positive warning for `eval/train` and `eval/test` because the validator treats deterministic `np.random.default_rng` slice selection as suspicious even though both evaluators load saved artifacts first.

## Fixes Applied

- Updated `scripts/run.sh` to call `scripts/evaluate.sh outputs` before train/test slice evaluation.
- Reworded `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md` so they describe the problem, scoring targets, and allowed research scope without revealing method internals.
- Reworded `data/__init__.py` to identify the package as open-set recognition gym data loaders.
- Verified CIFAR-10 and CIFAR-100 download URLs with `curl -I -L --max-time 15`; both resolve to HTTP 200 archives.

## Final Judgment

The workspace is ready to serve as a compact research gym. Improve-mode agents can build on the implemented SpHOR method and scored artifacts. From-scratch agents can use the method-agnostic data loaders, evaluators, and public guidance without being told the paper's specific algorithm.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact CIFAR-style reproduction rather than the full fine-grained SSB/ResNet-50 experiments from the paper.
