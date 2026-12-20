# Problem Definition

## Research Question

How can an image classifier trained with only a fixed set of known classes correctly classify known-class test images while rejecting images from classes that were never present during training?

## Why It Matters

Closed-set classifiers are often deployed in settings where the real world contains unseen categories. A useful open-set classifier should avoid confidently assigning these unknown inputs to known classes, especially when the unknowns are visually similar to known categories (for example CIFAR-100 animals and vehicles that resemble CIFAR-10 classes, or held-out CIFAR-10 classes).

## Success Criteria

A successful system keeps high closed-set accuracy on known classes and produces a per-image confidence score that separates known from unknown test images: high AUROC, high open-set classification rate (OSCR) and high balanced detection accuracy, with no loss of known-class accuracy. The training data is the CIFAR-10 training set of the known classes only, at a fixed model scale and training budget (see `scoring/CONSTRAINTS.md`); no unknown-class images may be used for training or calibration.
