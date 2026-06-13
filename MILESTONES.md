# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 22:03] - core_claim
- Implemented the actual SpHOR two-stage method: vMF alignment on normalized projections, learnable normalized label embeddings, representation-stage Mixup and label smoothing, orthogonality regularization, and frozen-feature classifier training.
- Reproduced the central open-set claim on the CIFAR10 to CIFAR100 legacy setting: SpHOR improves AUROC, OSCR, closed-set accuracy, and feature separability over the CE/MaxLogit baseline.
- Added a no-orthogonality ablation and method-independent feature metrics, including AS, NS, and dispersion, for deeper secondary-claim analysis.
