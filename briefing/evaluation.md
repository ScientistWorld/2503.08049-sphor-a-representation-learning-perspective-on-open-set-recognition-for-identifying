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
