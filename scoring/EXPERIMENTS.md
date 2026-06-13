# Experiment Overview

## cifar10_osr

This experiment tests the central open-set recognition goal in a compact CIFAR-10 setting: train with only known classes, then evaluate whether the system both classifies known examples and rejects held-out unknown examples. It also checks whether the learned feature space provides measurable separation between known and unknown samples.

The same experiment also includes a scored ablation artifact. It keeps the training data, model scale, and evaluation protocol fixed while removing one regularization constraint, so future agents can compare open-set metrics and feature-separation metrics against both the baseline and the constrained method.
