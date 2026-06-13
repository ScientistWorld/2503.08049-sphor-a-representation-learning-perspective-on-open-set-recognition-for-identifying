# Progress

## What Works

- Paper analysis is complete for the main method and metrics.
- Implemented a faithful scaled SpHOR training loop: stage-one vMF alignment with normalized projections, learnable class embeddings, label smoothing, Mixup, and orthogonality regularization; stage-two frozen-feature classifier training.
- Implemented a CE baseline and artifact-only evaluation for closed-set accuracy, AUROC, OSCR, DTACC, AS, and NS.

## Results

- No reproduced scores yet. The first GPU smoke job is prepared in `scripts/run.sh`.

## Remaining

- Run the prepared job, inspect `scoring/scores.json`, and iterate if SpHOR does not outperform the baseline on AUROC/OSCR.
- Expand to more seeds or a second split after the core claim is supported.

## Issues

- The paper states exact hyperparameters and SSB splits are in supplementary material, but the provided markdown does not include them.
- No public SpHOR code release was found in the paper text or a quick web search.

## Deviations from Paper

- Dataset/scale: the paper's primary SSB experiments use CUB, Stanford Cars, and FGVC-Aircraft with ResNet-50. This reproduction starts with a compact CIFAR-10 open-set split and CNN-32-scale backbone to validate the method within the available first-run budget.
- Protocol: the exact supplementary hyperparameters were unavailable in the provided paper conversion, so the implementation uses standard AdamW settings while preserving SpHOR's algorithmic computation.
