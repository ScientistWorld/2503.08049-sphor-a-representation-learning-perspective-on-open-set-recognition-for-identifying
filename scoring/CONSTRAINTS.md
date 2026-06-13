# Scientist Constraints

## Model

Use the CNN-32-scale encoder family provided in this workspace for the `cifar10_osr` experiment. The paper's legacy benchmark uses a CNN-32 backbone, so switching to a pretrained ResNet, ViT, or larger modern backbone would be resource scaling rather than a methodological improvement.

## Data

Use only the CIFAR-10 data downloaded by `scripts/download.sh` and the fixed known/unknown split in `data/cifar_osr.py`. Do not add external labeled data, pretrained feature extractors, CIFAR-100 examples, or web images for this compact gym experiment.

## Evaluation

Write artifacts in the same format consumed by `scripts/evaluate.sh`, and do not change `eval/` or `scoring/reference.json` when reporting comparable scores. The unknown test classes must not be used for training or threshold selection.

## Compliance Checklist

- [ ] Uses the fixed CIFAR-10 known/unknown class split from `data/cifar_osr.py`
- [ ] Uses a CNN-32-scale encoder, not a larger pretrained backbone
- [ ] Uses no external training images or labels
- [ ] Evaluates through `scripts/evaluate.sh` without importing method code
- [ ] Does not train on held-out unknown classes
