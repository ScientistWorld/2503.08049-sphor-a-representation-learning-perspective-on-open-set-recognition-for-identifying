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

## Remaining

- Run the fuller CIFAR10→CIFAR100 legacy benchmark, matching the paper's Table 3 setting more closely than the initial holdout proxy.
- Inspect `scoring/scores.json` and iterate if SpHOR does not outperform the baseline on AUROC/OSCR by a meaningful margin.
- Expand to more seeds or a second split after the core claim is supported.

## Issues

- The paper states exact hyperparameters and SSB splits are in supplementary material, but the provided markdown does not include them.
- No public SpHOR code release was found in the paper text or a quick web search.

## Deviations from Paper

- Dataset/scale: the paper's primary SSB experiments use CUB, Stanford Cars, and FGVC-Aircraft with ResNet-50. This reproduction starts with a compact CIFAR-10 open-set split and CNN-32-scale backbone to validate the method within the available first-run budget.
- Dataset/scale: after the smoke run, the next job uses the paper's legacy CIFAR10→CIFAR100 protocol shape: all CIFAR-10 classes are known and CIFAR-100 test samples are unknown.
- Protocol: the exact supplementary hyperparameters were unavailable in the provided paper conversion, so the implementation uses standard AdamW settings while preserving SpHOR's algorithmic computation.
