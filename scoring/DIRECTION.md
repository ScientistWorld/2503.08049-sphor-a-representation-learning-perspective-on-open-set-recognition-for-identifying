# Research Direction

## Research Problem

The task is open-set image recognition: train on known categories, classify known-category test images, and reject images from unseen categories. Improvements should address the relationship between learned feature representations and open-set detection, not only closed-set classification.

## Core Contribution

The paper's contribution is representation learning for open-set recognition before classifier training. Future work should improve how the training procedure shapes feature geometry so unknown classes are less likely to fall near known-class decision regions.

## Approach Scope

In-bounds work includes alternative spherical or directional representation objectives, different ways to model class directions or prototypes, improved handling of ambiguous training examples, and classifier-training changes that preserve the decoupled representation-first structure.

## Out of Bounds

Do not replace the problem with generic OOD detection using external outlier data. Do not rely on a larger pretrained backbone, generative model, ensemble, or external labeled data to win by scale. Do not change the fixed known/unknown split or tune thresholds on unknown test labels.
