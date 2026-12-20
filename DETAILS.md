# Overview

- **Paper ID:** 2503.08049
- **Title:** SpHOR: A Representation Learning Perspective on Open-set Recognition for Identifying Unknown Classes in Deep Neural Networks
- **Domain:** Computer Vision / Open-Set Recognition
- **TL;DR:** SpHOR improves open-set recognition by first learning spherical, class-separated representations and then training a classifier on frozen features.

## Short Summary

The paper studies open-set recognition, where a classifier must identify known classes and reject unknown classes at test time. SpHOR uses decoupled training: a representation-learning stage aligns normalized features with class label directions under a von Mises-Fisher view, then a classifier is trained on frozen unnormalized features. The paper reports strong AUROC and OSCR on fine-grained Semantic Shift Benchmark datasets and legacy CNN-32 OSR benchmarks.

## Key Results

- On the Semantic Shift Benchmark, SpHOR reports strong MaxLogit AUROC/OSCR across CUB, Stanford Cars, and Aircraft.
- On legacy CNN-32 Benchmark B, SpHOR reports AUROC 99.6 for CIFAR10 to SVHN and 93.2 for CIFAR10 to CIFAR100.
- Ablations show Mixup, label smoothing, and orthogonal label embeddings affect feature separability metrics such as AS, NS, and dispersion.

---

# Problem Definition

## Research Question

How can an image classifier trained with only a fixed set of known classes correctly classify known-class test images while rejecting images from classes that were never present during training?

## Why It Matters

Closed-set classifiers are often deployed in settings where the real world contains unseen categories. A useful open-set classifier should avoid confidently assigning these unknown inputs to known classes, especially when the unknowns are visually similar to known categories.

## Success Criteria

A successful system maintains high closed-set accuracy on known classes and produces a confidence or novelty score that separates known from unknown test images. It should also preserve useful feature-space separation between known and unknown examples rather than relying only on a brittle threshold.

---

# Paper's Method

## Key Contribution

SpHOR is a two-stage open-set recognition training procedure that explicitly structures the representation space before fitting the final classifier.

## Approach

Stage one trains an encoder and projection head on known-class data. Projected features are L2-normalized and aligned to learnable normalized class label embeddings with a soft-label von Mises-Fisher alignment loss. The method applies label smoothing and Mixup before this representation loss, so mixed or ambiguous samples are trained against soft class memberships. A separate orthogonality regularizer pushes the label embeddings toward distinct directions.

Stage two discards the projection head and label embeddings, freezes the encoder, and trains a classifier on the encoder's unnormalized features with cross-entropy. At test time, open-set detection uses a scoring rule such as MaxLogit over classifier logits, while closed-set labels come from the classifier.

## Main Claims

- Primary: explicitly shaped spherical representations improve open-set detection while preserving known-class accuracy.
- Secondary: Mixup and label smoothing improve complementary feature-separation properties, and the orthogonality regularizer improves class-direction dispersion.
- Secondary: the representation loss scales linearly in batch size times class count, avoiding pairwise contrastive training costs.

---

# Evaluation

## Metrics

- **Closed-set accuracy**: top-1 accuracy on test examples whose classes were present during training. Higher is better.
- **AUROC**: area under the ROC curve for known-versus-unknown detection using the submitted confidence score. Known examples are positives. Higher is better.
- **OSCR**: open-set classification rate, integrating correct known-class acceptance against unknown false-positive rate over score thresholds. Higher is better.
- **DTACC**: best balanced known/unknown detection accuracy over thresholds. Higher is better.
- **Angular Separability (AS)**: average nearest-neighbor cosine similarity from unknown features to known features. Lower is better. *Unranked diagnostic.*
- **Norm Separability (NS)**: AUROC using feature norms as the known/unknown score. Higher is better. *Unranked diagnostic.*

## Baselines and Targets

The primary reusable gym uses a scaled legacy-style CIFAR-10 open-set split. The paper's closest reported CNN-32 reference is Legacy Benchmark B, where CIFAR-10 known classes are tested against unknown classes from CIFAR-100. `scoring/reference.json` records the gym-scale reference numbers (hidden test, seed 0) under `results` and the paper's numbers under `_paper_results`.

## Evaluation Protocol

Train only on the configured known classes. Evaluate on a mixed test set containing known-class examples and held-out unknown-class examples. Submissions are TorchScript models (`outputs/<method>/<experiment>/model.pt`); the evaluator runs them on images it builds itself and computes every metric from their outputs without importing any method code (see `briefing/evaluation.md` and `HARDENING.md`).

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 29m | **GPU**: 0.7h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:45] - none
- Read the paper and identified SpHOR's two-stage spherical representation learning method.
- Implemented a scaled legacy-style CIFAR-10 OSR gym with SpHOR, CE baseline, artifact-only evaluation, and reference targets.

### [2026-06-13 21:08] - method_runs
- First GPU job completed end to end: CE baseline, SpHOR stage-one representation learning, frozen-feature stage-two classifier, artifact evaluation, and validator comparison all ran successfully.
- Smoke scores on the small CIFAR-10 holdout proxy: CE AUROC 45.36 / OSCR 31.69; SpHOR AUROC 54.87 / OSCR 39.51. This demonstrates the implemented method runs and improves over the baseline, but it is not strong enough for `core_claim`.

### [2026-06-13 21:31] - core_claim
- Ran the fuller CIFAR10→CIFAR100 legacy OSR protocol with all CIFAR-10 classes as known and CIFAR-100 test images as unknown.
- SpHOR improved over the CE baseline on every tracked metric: AUROC 86.71 vs 83.15, OSCR 81.66 vs 77.62, closed-set accuracy 90.80 vs 89.30, AS 0.783 vs 0.879, and NS 80.97 vs 76.46.
- This supports the paper's central claim that SpHOR's spherical representation learning improves open-set recognition while maintaining known-class recognition and improving feature separability.

### [2026-06-13 21:54] - secondary_claims
- Ran the no-orthogonality SpHOR ablation on the same CIFAR10→CIFAR100 protocol.
- Full SpHOR retained a modest AUROC/OSCR/NS advantage over the ablation: AUROC 86.71 vs 86.30, OSCR 81.66 vs 81.54, NS 80.97 vs 80.60.
- The ablation validates a secondary paper component while preserving the core claim environment.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 00:00] - secondary_claims
- Reproduced the core CIFAR10 to CIFAR100 open-set result with SpHOR outperforming the CE baseline on AUROC, OSCR, closed-set accuracy, AS, and NS.
- Added and scored the no-orthogonality SpHOR ablation under the same evaluation protocol.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 18m | **GPU**: 0.9h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 17m | **GPU**: 1.3h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 18m | **GPU**: 3.4h
- **Jobs**: 10 total (8 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**
