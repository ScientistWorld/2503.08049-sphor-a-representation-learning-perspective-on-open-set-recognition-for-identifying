# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 22:03] - core_claim
- Implemented the actual SpHOR two-stage method: vMF alignment on normalized projections, learnable normalized label embeddings, representation-stage Mixup and label smoothing, orthogonality regularization, and frozen-feature classifier training.
- Reproduced the central open-set claim on the CIFAR10 to CIFAR100 legacy setting: SpHOR improves AUROC, OSCR, closed-set accuracy, and feature separability over the CE/MaxLogit baseline.
- Added a no-orthogonality ablation and method-independent feature metrics, including AS, NS, and dispersion, for deeper secondary-claim analysis.

### [2026-06-13 22:08] - core_claim
- Continuation audit found no scored `cifar10_holdout` artifacts yet, so the extension remains unverified and the milestone stays at `core_claim`.
- Moved the shared CNN-32 encoder and classifier head out of `method/` into `data/models.py` so the baseline no longer imports from the paper-method package.
- Prepared a GPU job to run the CIFAR-10 holdout baseline, full SpHOR, no-orthogonality ablation, and refreshed evaluation.

### [2026-06-13 22:43] - core_claim
- CIFAR-10 holdout extension job completed and validated structurally, but the fixed split did not reproduce the paper's benefit: CE baseline AUROC 73.52, SpHOR AUROC 71.89, no-orthogonality AUROC 72.25.
- Kept the milestone at `core_claim` because the additional setting does not support SpHOR over the baseline.
- Added configurable CIFAR-10 known-class splits and prepared a retry on a documented OSR trial split rather than the arbitrary default split.

### [2026-06-13 23:13] - core_claim
- Documented CIFAR-10 holdout split retry completed successfully with known classes `0,1,3,4,5,9` and unknown classes `2,6,7,8`.
- The retry improved over the arbitrary split but still did not reproduce the paper's AUROC benefit: CE baseline AUROC 83.83, SpHOR AUROC 83.24, no-orthogonality AUROC 83.38.
- Kept the final milestone at `core_claim`: the CIFAR10 to CIFAR100 experiment supports the central SpHOR claim, while the added holdout setting remains a scored negative extension rather than `core_claim_plus`.

### [2026-06-13 23:39] - core_claim
- Audited the current implementation against the paper and found that Stage 2 froze encoder parameters but could still update BatchNorm running statistics.
- Fixed Stage 2 to keep the encoder in eval mode while training only the classifier head on frozen unnormalized features.
- Prepared a GPU revalidation job that reruns the core SpHOR CIFAR10 to CIFAR100 artifacts under the stricter freeze and adds Mixup/label-smoothing representation-stage ablations.

### [2026-06-13 23:46] - core_claim
- Final verification found generated scheduler logs, trajectory files, and CUDA cache files tracked in git; these were removed from the index and ignored.
- Made shell scripts resolve the workspace root from their own path instead of requiring `/home/user`.
- Prepared a full end-to-end verification job through `scripts/reproduce.sh` so canonical, train-slice, and test-slice scores are refreshed for every official experiment/method entry.

### [2026-06-14 00:50] - core_claim
- The full final verification job timed out after one hour, not because of divergence or code failure; it refreshed the CIFAR10-to-CIFAR100 core artifacts and the holdout CE baseline before being killed near the end of the holdout SpHOR rerun.
- Made `scripts/reproduce.sh` resumable so complete artifacts are skipped and final canonical/train/test scoring still runs at the end.
- Prepared a continuation job that removes only the stale holdout method outputs, reruns those two artifacts with the fixed Stage-2 frozen encoder, and refreshes all score files.

### [2026-06-14 01:13] - core_claim
- Continuation verification job completed successfully and `python validate.py --compare` passed all scoring and structure checks.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json` after rerunning the stale holdout method artifacts.
- Final verified milestone remains `core_claim`: the CIFAR10-to-CIFAR100 experiment supports the paper's central claim, while the single CIFAR-10 holdout extension is useful but not strong enough to claim `core_claim_plus`.

### [2026-12-20] - core_claim
- Hardening (see `HARDENING.md`): submissions are TorchScript models run by the evaluator on hidden images
  it builds itself. Every method on disk is scored, failures get worst values, DTACC is balanced, and the
  feature metrics are unranked. The test was enlarged to 5,000/5,000 (osr) and 3,000/2,000 (holdout).
- The six reference runs were retrained from the final code, each alone on a GPU. Hidden test:
  - SpHOR osr AUROC 86.00 vs CE 83.98, holdout 84.46 vs 82.06;
  - six-seed SpHOR vs three-seed CE gap: +2.64 osr AUROC (7.1 SE), +3.43 holdout (3.2 SE).
- The core claim now holds beyond seed noise on both experiments; milestone stays `core_claim`.
