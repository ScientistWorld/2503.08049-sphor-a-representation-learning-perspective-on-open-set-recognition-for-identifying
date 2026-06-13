# Experiment Overview

## cifar10_osr

This experiment tests the central open-set recognition goal from the paper's Legacy Benchmark B: train on CIFAR-10 known classes, then evaluate whether the system both classifies CIFAR-10 examples and rejects CIFAR-100 unknown examples. It also checks whether the learned feature space provides measurable separation between known and unknown samples.

The same experiment also includes a scored ablation artifact. It keeps the training data, model scale, and evaluation protocol fixed while removing one regularization constraint, so future agents can compare open-set metrics and feature-separation metrics against both the baseline and the constrained method.

## cifar10_holdout

This experiment adds a second legacy setting using CIFAR-10 only: train on a scripted subset of known classes and evaluate against held-out CIFAR-10 classes. It is intended to show whether the same open-set benefit appears when the unknowns come from the same dataset rather than CIFAR-100. The paper reports this benchmark as a five-split average; this compact gym records the explicit split used by the reproduction scripts.
