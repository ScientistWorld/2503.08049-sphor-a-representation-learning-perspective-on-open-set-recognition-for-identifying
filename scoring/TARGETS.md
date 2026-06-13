# Evaluation Targets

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

## Ablation: cifar10_osr

The orthogonality-related variant should be scored beside the full method so improvements cannot come only from removing the representation constraint without measurement.
- **Methods**: `sphor`, `sphor_no_orthogonal`
- **Metrics**: `auroc`, `oscr`, `dtacc`, `as`, `ns`
- **Run**: `bash scripts/evaluate.sh outputs`
