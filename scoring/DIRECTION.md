# Research Direction

## Research Problem

The task is open-set image recognition: train on known categories, classify known-category test images, and reject images from unseen categories. Improvements should address the relationship between learned feature representations and open-set detection, not only closed-set classification.

## Research Focus

Future work should improve how training produces features and confidence scores that keep unknown-class examples away from known-class decision regions while preserving known-class classification.

## Approach Scope

In-bounds work includes changes to feature learning, confidence scoring, class-conditional structure, handling of ambiguous training examples, and classifier training, as long as the fixed data, model scale, and evaluation protocol are preserved.

## Out of Bounds

Do not replace the problem with generic OOD detection using external outlier data. Do not rely on a larger pretrained backbone, generative model, ensemble, or external labeled data to win by scale. Do not change the fixed known/unknown split or tune thresholds on unknown test labels.
