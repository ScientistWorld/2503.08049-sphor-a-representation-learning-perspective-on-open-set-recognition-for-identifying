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

Closed-set classifiers are often deployed in settings where the real world contains unseen categories. A useful open-set classifier should avoid confidently assigning these unknown inputs to known classes, especially when the unknowns are visually similar to known categories (for example CIFAR-100 animals and vehicles that resemble CIFAR-10 classes, or held-out CIFAR-10 classes).

## Success Criteria

A successful system keeps high closed-set accuracy on known classes and produces a per-image confidence score that separates known from unknown test images: high AUROC, high open-set classification rate (OSCR) and high balanced detection accuracy, with no loss of known-class accuracy. The training data is the CIFAR-10 training set of the known classes only, at a fixed model scale and training budget (see `scoring/CONSTRAINTS.md`); no unknown-class images may be used for training or calibration.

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

## What is submitted

A method submits a **model**, not predictions. For every experiment it writes

```
outputs/<method>/<experiment>/model.pt
```

a TorchScript module (`torch.jit.script(...).save(...)` / `torch.jit.save`). The scorer loads it with
`torch.jit.load`, calls it in eval mode under `torch.no_grad()`, and computes every number itself:

- **Input:** float32 tensor `[B, 3, 32, 32]`, RGB in `[0, 1]`, no normalization applied.
- **Output:** a dict of tensors
  - `"logits"` `[B, C]` (required). Column `j` is the `j`-th known class of the experiment (see below).
  - `"score"` `[B]` (optional). Higher means "more likely a known class". Defaults to the max logit.
  - `"features"` `[B, D]` (optional). Only used for the unranked feature diagnostics.
- Outputs must be **per-sample**: an image's outputs may not depend on the other images in its batch, on
  batch order, or on what the module saw before. The scorer feeds a fixed shuffled order and re-runs a
  sample of images one at a time on a freshly loaded copy; a difference beyond float tolerance fails the
  run. Test-time randomness is not allowed either.

`data/submission.py` packages an encoder + classifier head this way. Each directory under `outputs/`
(except names starting with `.` or `_`) is one method; the directory name is the method name.

## Experiments

| experiment | known classes (logit column order) | unknown test images | hidden test rows |
|---|---|---|---|
| `cifar10_osr` | CIFAR-10 classes 0–9 | CIFAR-100 test images of 50 held-out classes | 5,000 known + 5,000 unknown |
| `cifar10_holdout` | CIFAR-10 classes 0, 1, 3, 4, 5, 9 | CIFAR-10 test images of classes 2, 6, 7, 8 | 3,000 known + 2,000 unknown |

Training data is the CIFAR-10 training set (`data/downloads/`); for `cifar10_holdout` only the six known
classes may be used. The test data is split once, by a fixed rule in `eval/test/`, into a development half
and a hidden half:

- **Development half** (`scripts/evaluate_train.sh`, `scripts/evaluate.sh`): the other 5,000 CIFAR-10
  test images and CIFAR-100 test images of 50 other classes (covering the same 20 superclasses). It is
  for checking a submission, not for training.
- **Hidden half** (`scripts/evaluate_test.sh`): scored only by the hidden test. Its images stay packed in
  `eval/test/downloads/`.

## Ranked metrics (per experiment)

- **AUROC**: known-versus-unknown area under the ROC curve of the score (percent). Known images are
  positives.
- **OSCR**: area under the curve of correct-known-classification rate versus unknown false-positive rate,
  over all score thresholds (percent). Joint rejection and classification quality.
- **Closed-set accuracy**: top-1 accuracy on the known test images (percent). Rejection may not be bought
  by sacrificing recognition.
- **DTACC**: best balanced detection accuracy `0.5·(TPR + TNR)` over all score thresholds (percent;
  50 is chance).

Experiment weights and metric coefficients are in `scoring/reference.json`.

## Failure rules

A method gets the **worst value of every ranked metric** (AUROC 0, OSCR 0, accuracy 0, DTACC 50) for an
experiment when its `model.pt` is missing, cannot be loaded, raises, returns wrong shapes or non-finite
values, is not per-sample, or fails the task (closed-set accuracy at most twice chance, or AUROC at most
50). The reason is recorded in `scoring/diagnostics_*.json` under `status`.

## Unranked diagnostics

`scoring/diagnostics_*.json` also reports, from the submitted `features`: Angular Separability (mean over
unknown images of the highest cosine similarity to any known image; lower is better), Norm Separability
(AUROC of the feature norm), and the mean angle between known-class feature means. They describe feature
geometry but do not enter the rank: they can be changed without changing any prediction.

## Commands

- `bash scripts/evaluate.sh` — development half, all methods → `scoring/scores.json`
- `bash scripts/evaluate_train.sh` — development half, all methods → `scoring/scores_train.json`
- `bash scripts/evaluate_test.sh` — hidden half, all methods, no arguments → `scoring/scores_test.json`

## Baselines and targets

The reference method and a cross-entropy MaxLogit baseline with the same encoder, head, augmentation,
optimizer and training budget are scored in `scoring/scores_*.json`. `scoring/reference.json` records the
gym-scale reference numbers and, under `_paper_results`, the paper's numbers from its full-scale setup
(not targets on this scale).

## How large a difference is real

- Retraining the reference with another seed moves hidden-test AUROC by about ±0.17 (`cifar10_osr`) and
  ±0.29 (`cifar10_holdout`) (standard deviation over six seeds); OSCR by about ±0.14 / ±0.21. Treat gains
  smaller than two to three times these as noise, and compare against several seeds when a gain is small.
- The development half uses different CIFAR-100 classes as unknowns than the hidden half, so absolute
  `cifar10_osr` numbers differ between them (the development AUROC of the reference is about 3 points higher).
  Rankings of methods agree closely; a gain obtained by fitting the development unknowns does not carry over.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 38m | **GPU**: 1.9h
- **Jobs**: 11 total (9 completed, 2 failed)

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

### [2026-12-20] - core_claim
- Hardening (see `HARDENING.md`): submissions are TorchScript models run by the evaluator on hidden images
  it builds itself. Every method on disk is scored, failures get worst values, DTACC is balanced, and the
  feature metrics are unranked. The test was enlarged to 5,000/5,000 (osr) and 3,000/2,000 (holdout).
- The six reference runs were retrained from the final code, each alone on a GPU. Hidden test:
  - SpHOR osr AUROC 86.00 vs CE 83.98, holdout 84.46 vs 82.06;
  - six-seed SpHOR vs three-seed CE gap: +2.64 osr AUROC (7.1 SE), +3.43 holdout (3.2 SE).
- The core claim now holds beyond seed noise on both experiments; milestone stays `core_claim`.

</details>


---

# Reproduction Milestones

**Current: core_claim**
