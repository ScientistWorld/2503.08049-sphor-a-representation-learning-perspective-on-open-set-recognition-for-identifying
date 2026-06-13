# Train/Test Evaluation Design Notes

## Checked

- Read `eval/train/`, `eval/test/`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` side by side.
- Confirmed the test script calls `eval.test.evaluate`, writes `scoring/scores_test.json`, and aligns test entries to `scoring/scores_train.json` when present.
- Grepped for train/test cross-imports, hardcoded `METHOD_NAME` defaults, paper-agreement metric names, and accidental writes to `scoring/scores.json`.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split evaluation scripts.

## Changed

- Replaced the unknown-row random split with a held-out unknown-category split when artifacts contain `original_labels`.
  - Known examples are still split within known class.
  - Unknown examples are split by original unknown category, with balanced category counts between train and test.
  - This makes a method tuned to the visible unknown categories more likely to regress on the held-out test slice.
- Added artifact sanity checks for `original_labels` metadata.
  - `cifar10_holdout` labels and known flags must match `original_labels` plus `known_classes`.
  - `cifar10_osr` unknown rows must have label `-1`; known rows must have CIFAR-10 labels matching their original labels.
  - This reduces the shortcut where a method emits convenient labels or known flags inside its own artifact.
- Added duplicate experiment/method detection so later artifacts cannot silently overwrite earlier scores.
- Added the required metric `description` fields in `scoring/reference.json` without changing experiments or paper-reported result entries.

## Runtime Concerns For Runner Iteration

- The stronger unknown-category split should be checked on actual artifacts for enough per-slice unknown coverage, especially the compact `cifar10_holdout` split with only four unknown CIFAR-10 classes.
- Ground-truth validation is strongest for `.npz` artifacts that include `original_labels` and `known_classes`. If a future method emits another supported format without those fields, the evaluator can still score it but cannot fully verify label/known integrity.
- The paper markdown path provided in the prompt was not present in this workspace, so metric-choice review was based on existing repo documentation, method outputs, and scoring files.
