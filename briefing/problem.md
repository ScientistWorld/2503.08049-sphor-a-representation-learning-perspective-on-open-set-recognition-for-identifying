# Problem Definition

## Research Question

How can an image classifier trained with only a fixed set of known classes correctly classify known-class test images while rejecting images from classes that were never present during training?

## Why It Matters

Closed-set classifiers are often deployed in settings where the real world contains unseen categories. A useful open-set classifier should avoid confidently assigning these unknown inputs to known classes, especially when the unknowns are visually similar to known categories.

## Success Criteria

A successful system maintains high closed-set accuracy on known classes and produces a confidence or novelty score that separates known from unknown test images. It should also preserve useful feature-space separation between known and unknown examples rather than relying only on a brittle threshold.
