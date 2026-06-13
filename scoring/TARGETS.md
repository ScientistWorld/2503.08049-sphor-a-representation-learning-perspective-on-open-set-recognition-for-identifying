# Evaluation Targets

## Primary: cifar10_osr

Tests whether a classifier trained on known CIFAR-10 classes can detect held-out unknown classes while still classifying known classes.
- **Metric**: `auroc` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs`

## Constraint: cifar10_osr

Known-class recognition must not be sacrificed to improve rejection.
- **Metric**: `closed_set_acc` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs`

## Constraint: cifar10_osr

Feature geometry should separate known and unknown examples, not only tune a logit threshold.
- **Metrics**: `as` (lower is better), `ns` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs`
