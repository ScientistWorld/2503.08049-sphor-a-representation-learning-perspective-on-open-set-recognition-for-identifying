# Scientist Constraints

## Model

Use the CNN-32-scale encoder family provided in this workspace for the `cifar10_osr` experiment. The paper's legacy benchmark uses a CNN-32 backbone, so switching to a pretrained ResNet, ViT, or larger modern backbone would be resource scaling rather than a methodological improvement.

## Data

Use only the CIFAR-10 and CIFAR-100 data downloaded by `scripts/download.sh` and the known/unknown splits configured by the reproduction scripts. Do not tune the CIFAR-10 holdout split after seeing results, add external labeled data, pretrained feature extractors, additional datasets, or web images for these compact gym experiments.

## Evaluation

Write artifacts in the same format consumed by `scripts/evaluate.sh`, and do not change `eval/` or `scoring/reference.json` when reporting comparable scores. The unknown test classes must not be used for training or threshold selection.

## Compliance Checklist

- [ ] Uses the CIFAR-10/CIFAR-100 known/unknown splits configured by the scripts
- [ ] Uses a CNN-32-scale encoder, not a larger pretrained backbone
- [ ] Uses no external training images or labels
- [ ] Evaluates through `scripts/evaluate.sh` without importing method code
- [ ] Does not train on held-out unknown classes
