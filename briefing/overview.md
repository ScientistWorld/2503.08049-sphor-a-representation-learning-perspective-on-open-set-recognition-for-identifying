# Overview

- **Paper ID:** 2503.08049
- **Title:** SpHOR: A Representation Learning Perspective on Open-set Recognition for Identifying Unknown Classes in Deep Neural Networks
- **Domain:** Computer Vision / Open-Set Recognition
- **TL;DR:** SpHOR improves open-set recognition by first learning spherical, class-separated representations and then training a classifier on frozen features.

## Short Summary

The paper studies open-set recognition, where a classifier must identify known classes and reject unknown classes at test time. SpHOR uses decoupled training: a representation-learning stage aligns normalized features with class label directions under a von Mises-Fisher view, then a classifier is trained on frozen unnormalized features. The paper reports strong AUROC and OSCR on fine-grained Semantic Shift Benchmark datasets and legacy CNN-32 OSR benchmarks.

## Key Results

- On the Semantic Shift Benchmark, SpHOR reports strong MaxLogit AUROC/OSCR across CUB, Stanford Cars, and Aircraft.
- On legacy CNN-32 Benchmark B, SpHOR reports AUROC 99.6 for CIFAR10 to SVHN and 93.2 for CIFAR10 to CIFAR100.
- Ablations show Mixup, label smoothing, and orthogonal label embeddings affect feature separability metrics such as AS, NS, and dispersion.
