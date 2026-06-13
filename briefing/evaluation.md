# Evaluation

## Metrics

- **Closed-set accuracy**: top-1 accuracy on test examples whose classes were present during training. Higher is better.
- **AUROC**: area under the ROC curve for known-versus-unknown detection using the submitted confidence score. Known examples are positives. Higher is better.
- **OSCR**: open-set classification rate, integrating correct known-class acceptance against unknown false-positive rate over score thresholds. Higher is better.
- **DTACC**: best balanced known/unknown detection accuracy over thresholds. Higher is better.
- **Angular Separability (AS)**: average nearest-neighbor cosine similarity from unknown features to known features. Lower is better.
- **Norm Separability (NS)**: AUROC using feature norms as the known/unknown score. Higher is better.

## Baselines and Targets

The primary reusable gym uses a scaled legacy-style CIFAR-10 open-set split. The paper's closest reported CNN-32 reference is Legacy Benchmark B, where CIFAR-10 known classes are tested against unknown classes from CIFAR-100. The reference file records the paper's CE-style baseline and proposed-method targets from that setting, with additional feature-separation targets from the paper's ablation analysis.

## Evaluation Protocol

Train only on the configured known classes. Evaluate on a mixed test set containing known-class examples and held-out unknown-class examples. Submissions must write artifacts with logits, mapped labels, known/unknown flags, and feature vectors; `scripts/evaluate.sh` computes all metrics from those artifacts without importing any method code.
