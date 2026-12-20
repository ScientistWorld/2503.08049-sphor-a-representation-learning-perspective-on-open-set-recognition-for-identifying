# Experiment Overview

Both experiments are scored by running the submitted model on test images that only the scorer holds;
the scorer builds the labels and computes every number. Ranked metrics: AUROC, OSCR, closed-set accuracy
and balanced detection accuracy (DTACC).

## cifar10_osr (weight 0.7)

Establishes the central open-set claim on the legacy CIFAR-10 → CIFAR-100 setting: a model trained on the
ten CIFAR-10 classes must classify CIFAR-10 test images and give lower confidence to CIFAR-100 test images
from classes never seen in training. CIFAR-100 contains many classes that look like CIFAR-10 classes
(other vehicles and mammals), so the unknowns are close to the known classes rather than out of
distribution. The hidden test uses 5,000 CIFAR-10 test images and 5,000 images from 50 CIFAR-100 classes;
the development slice uses the other 5,000 CIFAR-10 test images and the other 50 CIFAR-100 classes.
Closed-set accuracy and OSCR check that rejection is not bought by losing known-class accuracy.

## cifar10_holdout (weight 0.3)

Tests whether the same benefit holds when the unknowns come from the same dataset: train on six CIFAR-10
classes (0, 1, 3, 4, 5, 9) and reject the held-out classes 2, 6, 7, 8 (bird, frog, horse, ship). The split is
fixed by the scorer. Hidden test: 3,000 known and 2,000 unknown CIFAR-10 test images; the development
slice uses the other half of the test images.

## Unranked diagnostics

For both experiments the scorers also report feature-geometry diagnostics (angular and norm separability
of unknown from known test images, and the spread of known-class feature means) from the submitted
features. They are reported for analysis only and do not enter the rank.
