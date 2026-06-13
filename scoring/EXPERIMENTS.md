# Experiment Overview

## cifar10_osr

This experiment tests the central open-set recognition goal in a legacy benchmark setting: train on CIFAR-10 known classes, then evaluate whether the system both classifies CIFAR-10 examples and rejects CIFAR-100 unknown examples. It also checks whether submitted feature vectors provide measurable separation between known and unknown samples.

The same experiment includes a scored comparison variant. It keeps the training data, model scale, and evaluation protocol fixed while changing one part of the submitted training setup, so future agents can compare open-set metrics and feature-separation metrics against both reference outputs.

## cifar10_holdout

This experiment adds a second setting using CIFAR-10 only: train on a scripted subset of known classes and evaluate against held-out CIFAR-10 classes. It is intended to show whether the same open-set benefit appears when the unknowns come from the same dataset rather than CIFAR-100. The compact gym records the explicit split used by the reproduction scripts.
