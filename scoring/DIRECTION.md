# Research Direction

## Research Problem

Open-set image recognition: train on known categories, classify known-category test images, and reject
images from unseen categories, including unseen categories that look like known ones.

## Research Focus

Improve how training shapes features and confidence scores so that unknown-class images land away from
known-class decision regions, without losing known-class accuracy, at a fixed model scale and training
budget.

## Approach Scope

In bounds: representation-learning objectives, regularizers, handling of ambiguous or mixed training
examples, classifier training, augmentation, optimization within the budget, and the scoring rule that
turns a model's per-image outputs into a confidence score (logit-, feature- or hybrid-based, including
scores that use stored features of the allowed training images).

## Out of Bounds

- Winning by scale: more training epochs than the budget, larger or pretrained backbones, ensembles.
- Using unknown-class data in any form: CIFAR-100, CIFAR-10 classes 2, 6, 7, 8 in `cifar10_holdout`,
  external outlier datasets, or the development/test images.
- Transductive or batch-dependent inference, test-time adaptation, or anything that makes an image's
  score depend on other test images.
- Changing the known/unknown split, the scorers or the reference file.
