# Progress

## What Works

- Paper analysis is complete for the main method and metrics.
- Implemented a faithful scaled SpHOR training loop: stage-one vMF alignment with normalized projections, learnable class embeddings, label smoothing, Mixup, and orthogonality regularization; stage-two frozen-feature classifier training.
- Implemented a CE baseline and artifact-only evaluation for closed-set accuracy, AUROC, OSCR, DTACC, AS, and NS.

## Results

- First GPU smoke job completed on the compact CIFAR-10 holdout proxy:
  - CE baseline: closed-set accuracy 56.39, AUROC 45.36, OSCR 31.69, DTACC 60.00, AS 0.987, NS 47.26.
  - SpHOR: closed-set accuracy 62.89, AUROC 54.87, OSCR 39.51, DTACC 60.83, AS 0.974, NS 49.82.
- This reaches `method_runs`: the actual SpHOR training procedure executes end to end and improves over the baseline, but the result is too weak for `core_claim`.
- Fuller CIFAR10→CIFAR100 legacy run completed:
  - CE baseline: closed-set accuracy 89.30, AUROC 83.15, OSCR 77.62, DTACC 92.05, AS 0.879, NS 76.46.
  - SpHOR: closed-set accuracy 90.80, AUROC 86.71, OSCR 81.66, DTACC 93.04, AS 0.783, NS 80.97.
- This reaches `core_claim`: SpHOR improves open-set detection, joint OSR/classification, known-class accuracy, and representation separability over the CE baseline.
- No-orthogonality ablation completed on the same CIFAR10→CIFAR100 protocol:
  - SpHOR without the orthogonality regularizer: closed-set accuracy 90.90, AUROC 86.30, OSCR 81.54, DTACC 93.08, AS 0.780, NS 80.60.
  - Compared with full SpHOR, the regularizer modestly improves AUROC, OSCR, and NS in this scaled run, while DTACC/closed accuracy are within run noise.
- This supports part of the paper's secondary analysis: the orthogonality ablation is represented by a runnable method variant and scored artifact. The broader Mixup/label-smoothing ablation remains future work.
- Continuation audit found that the prepared second paper-backed legacy setting, `cifar10_holdout`, has not produced artifacts or scores yet. The next job will generate those artifacts and re-score both experiments with the newly added `dispersion_deg` metric.

## Remaining

- Run the prepared `cifar10_holdout` extension job and compare against the paper's Legacy Benchmark A CIFAR-10 AUROC references.
- Expand to more seeds for tighter confidence intervals.
- Reproduce the paper's SSB fine-grained benchmarks if a larger compute budget and exact supplementary split details become available.

## Issues

- The paper states exact hyperparameters and SSB splits are in supplementary material, but the provided markdown does not include them.
- No public SpHOR code release was found in the paper text or a quick web search.
- The ablation job's training/evaluation completed, but the first validator pass failed because `sphor_no_orthogonal` was missing from `reference.json`; the reference metadata now includes the paper-reported ablation AUROC/DTACC values.
- Continuation audit found placeholder reference values for metrics not reported by the paper's CIFAR10 to CIFAR100 table. These were removed from `scoring/reference.json`; reproduced `scores.json` still reports the full local metric suite.
- The login-node Python environment lacks NumPy, and Apptainer is not available on the login PATH, so refreshed evaluation with `dispersion_deg` is deferred to the submitted container job rather than installing packages locally.
- Continuation audit found that the CE baseline imported the shared CNN-32 backbone from `method/`. This has been fixed by moving the method-agnostic encoder and classifier head to `data/models.py`; SpHOR-specific projection, label embeddings, and losses remain in `method/`.

## Deviations from Paper

- Dataset/scale: the paper's primary SSB experiments use CUB, Stanford Cars, and FGVC-Aircraft with ResNet-50. This reproduction starts with a compact CIFAR-10 open-set split and CNN-32-scale backbone to validate the method within the available first-run budget.
- Dataset/scale: after the smoke run, the next job uses the paper's legacy CIFAR10→CIFAR100 protocol shape: all CIFAR-10 classes are known and CIFAR-100 test samples are unknown.
- Dataset/scale: the prepared extension adds the paper's legacy CIFAR-10 holdout protocol shape, using a fixed 6-known/4-unknown CIFAR-10 split rather than the paper's five-split average.
- Protocol: the exact supplementary hyperparameters were unavailable in the provided paper conversion, so the implementation uses standard AdamW settings while preserving SpHOR's algorithmic computation.
