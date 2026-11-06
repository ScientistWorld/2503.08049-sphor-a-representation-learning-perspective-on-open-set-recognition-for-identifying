# SphOR: A Representation Learning Perspective on Open-set Recognition for Identifying Unknown Classes in Deep Learning Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.08049"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.08049-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.08049](https://arxiv.org/abs/2503.08049) |
|:---|:---|
| **Domain** | Computer Vision / Open-Set Recognition |
| **TL;DR** | SpHOR improves open-set recognition by first learning spherical, class-separated representations and then training a classifier on frozen features. |

## Summary

The paper studies open-set recognition, where a classifier must identify known classes and reject unknown classes at test time. SpHOR uses decoupled training: a representation-learning stage aligns normalized features with class label directions under a von Mises-Fisher view, then a classifier is trained on frozen unnormalized features. The paper reports strong AUROC and OSCR on fine-grained Semantic Shift Benchmark datasets and legacy CNN-32 OSR benchmarks.

## Problem

How can an image classifier trained with only a fixed set of known classes correctly classify known-class test images while rejecting images from classes that were never present during training?

## The paper's method

SpHOR is a two-stage open-set recognition training procedure that explicitly structures the representation space before fitting the final classifier.

## Key results of the paper

- On the Semantic Shift Benchmark, SpHOR reports strong MaxLogit AUROC/OSCR across CUB, Stanford Cars, and Aircraft.
- On legacy CNN-32 Benchmark B, SpHOR reports AUROC 99.6 for CIFAR10 to SVHN and 93.2 for CIFAR10 to CIFAR100.
- Ablations show Mixup, label smoothing, and orthogonal label embeddings affect feature separability metrics such as AS, NS, and dispersion.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | -22.1 |
| `gpt-5.6-luna-xhigh` | -35.3 |
| `gpt-5.6-terra-xhigh` | -69.8 |
| `gpt-5.5-xhigh` | -115.4 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2503.08049 --mode innovate --agent claude-code
sw evaluate 2503.08049
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

