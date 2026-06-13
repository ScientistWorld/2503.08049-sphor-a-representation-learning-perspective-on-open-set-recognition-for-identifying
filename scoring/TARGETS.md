# Evaluation Targets

## Score Files

Use `bash scripts/evaluate.sh outputs` for the canonical visible score written to `scoring/scores.json`. The workspace also includes split scoring for shortcut checks: `bash scripts/evaluate_train.sh outputs` writes `scoring/scores_train.json`, and `bash scripts/evaluate_test.sh outputs` writes `scoring/scores_test.json` for the same discovered experiment/method entries.

## Primary: cifar10_osr

Tests whether a classifier trained on CIFAR-10 known classes can detect CIFAR-100 unknown classes while still classifying known classes.
- **Metric**: `auroc` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs`

## Additional Setting: cifar10_holdout

Tests the same open-set goal on the paper's legacy CIFAR-10 split shape, where some CIFAR-10 classes are known and the remaining CIFAR-10 classes are unknown.
- **Metric**: `auroc` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs`

## Constraint: cifar10_osr

Known-class recognition must not be sacrificed to improve rejection.
- **Metric**: `closed_set_acc` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs`

## Constraint: cifar10_osr

Feature geometry should separate known and unknown examples, not only tune a logit threshold.
- **Metrics**: `as` (lower is better), `ns` (higher is better), `dispersion_deg` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs`

## Comparison Variant: cifar10_osr

The provided comparison variant should be scored beside the reference method so improvements cannot come from changing the submitted training setup without measurement.
- **Methods**: reference method and comparison variant entries in `scoring/scores.json`
- **Metrics**: `auroc`, `oscr`, `dtacc`, `as`, `ns`
- **Run**: `bash scripts/evaluate.sh outputs`
