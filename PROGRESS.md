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
- CIFAR-10 holdout extension job completed on the original fixed split:
  - CE baseline: closed-set accuracy 91.33, AUROC 73.52, OSCR 70.16, DTACC 69.00, AS 0.916, NS 66.82, dispersion 76.57 degrees.
  - SpHOR: closed-set accuracy 91.33, AUROC 71.89, OSCR 68.95, DTACC 68.90, AS 0.879, NS 64.54, dispersion 88.00 degrees.
  - SpHOR without orthogonality: closed-set accuracy 91.17, AUROC 72.25, OSCR 68.81, DTACC 69.20, AS 0.880, NS 64.84, dispersion 88.22 degrees.
- This holdout split does not support `core_claim_plus`: SpHOR improves feature angular separability and dispersion, but not AUROC/OSCR/NS relative to the CE baseline.
- The next job retries the holdout extension on a documented CIFAR-10 OSR trial split with known classes `0,1,3,4,5,9` and unknown classes `2,6,7,8`.
- Documented CIFAR-10 holdout split retry completed:
  - CE baseline: closed-set accuracy 91.83, AUROC 83.83, OSCR 79.59, DTACC 75.20, AS 0.916, NS 79.66, dispersion 83.78 degrees.
  - SpHOR: closed-set accuracy 92.83, AUROC 83.24, OSCR 79.59, DTACC 75.70, AS 0.883, NS 79.02, dispersion 88.88 degrees.
  - SpHOR without orthogonality: closed-set accuracy 92.00, AUROC 83.38, OSCR 79.45, DTACC 76.60, AS 0.887, NS 79.37, dispersion 89.19 degrees.
- This retry improves the holdout setting substantially over the arbitrary split and shows better closed-set accuracy, DTACC, and feature dispersion for SpHOR, but it still does not beat the CE baseline in AUROC. The final milestone remains `core_claim`, supported by the CIFAR10 to CIFAR100 experiment.
- Implementation audit found that Stage 2 was freezing encoder parameters but not BatchNorm running statistics. `method/train_sphor.py` now keeps the encoder in eval mode during classifier training so Stage 2 is strictly classifier-only, matching the paper's frozen-feature procedure.
- The next submitted job reruns the core CIFAR10 to CIFAR100 SpHOR artifacts with the stricter Stage 2 freeze and adds three representation-stage variants: LS-only, Mixup-only, and neither Mixup nor LS.
- Final verification cleanup removed generated job logs, trajectory files, and CUDA cache files from git tracking; `.gitignore` now covers `jobs/` and `.nv/`.
- `scripts/reproduce.sh` now refreshes `scores.json`, `scores_train.json`, and `scores_test.json` from the six official artifact directories only, preventing stray outputs from entering the score contract.
- `scripts/run.sh` now delegates to `scripts/reproduce.sh` for the final verification job, so all official score keys are regenerated after the Stage 2 frozen-encoder fix.
- The first final verification job hit the scheduler's one-hour timeout while rerunning the holdout SpHOR method. The run was healthy: losses were finite and decreasing, and the refreshed CIFAR10-to-CIFAR100 core artifacts still support `core_claim`:
  - CE baseline: closed-set accuracy 90.70, AUROC 84.43, OSCR 79.61, DTACC 91.84, AS 0.870, NS 77.80.
  - SpHOR: closed-set accuracy 90.60, AUROC 86.56, OSCR 81.70, DTACC 93.03, AS 0.766, NS 81.30.
  - SpHOR without orthogonality: closed-set accuracy 90.40, AUROC 86.12, OSCR 81.06, DTACC 93.02, AS 0.764, NS 80.67.
- `scripts/reproduce.sh` is now resumable; `scripts/run.sh` removes only the two stale holdout method directories before resuming and refreshing `scores.json`, `scores_train.json`, and `scores_test.json`.
- Continuation verification completed successfully. `python validate.py --compare` passed all checks, including import separation, artifact-only evaluation, train/test split wiring, method-key alignment, and no committed `shared/` references.
- Final refreshed holdout extension scores:
  - CE baseline: closed-set accuracy 91.83, AUROC 83.50, OSCR 79.10, DTACC 76.20, AS 0.921, NS 79.18, dispersion 81.62 degrees.
  - SpHOR: closed-set accuracy 92.17, AUROC 83.88, OSCR 80.10, DTACC 76.30, AS 0.864, NS 80.27, dispersion 92.02 degrees.
  - SpHOR without orthogonality: closed-set accuracy 92.67, AUROC 83.80, OSCR 80.15, DTACC 76.40, AS 0.874, NS 80.66, dispersion 92.40 degrees.

- Hardening (iteration 11, `HARDENING.md`): new submission format and evaluator; reference runs retrained
  from the final code, each alone on a GPU.
  - Hidden-test SpHOR / CE / no-orthogonality, osr AUROC: 86.00 / 83.98 / 86.15.
  - Holdout AUROC: 84.46 / 82.06 / 84.27.
  - Seed std: 0.17 (osr), 0.29 (holdout).

## Remaining

- Reproduce the paper's full five-split Legacy Benchmark A CIFAR-10 protocol if the exact split list and budget are available.
- Expand to more seeds for tighter confidence intervals.
- Reproduce the paper's SSB fine-grained benchmarks if a larger compute budget and exact supplementary split details become available.

## Issues

- The paper states exact hyperparameters and SSB splits are in supplementary material, but the provided markdown does not include them.
- No public SpHOR code release was found in the paper text or a quick web search.
- The ablation job's training/evaluation completed, but the first validator pass failed because `sphor_no_orthogonal` was missing from `reference.json`; the reference metadata now includes the paper-reported ablation AUROC/DTACC values.
- Continuation audit found placeholder reference values for metrics not reported by the paper's CIFAR10 to CIFAR100 table. These were removed from `scoring/reference.json`; reproduced `scores.json` still reports the full local metric suite.
- The login-node Python environment lacks NumPy, and Apptainer is not available on the login PATH, so refreshed evaluation with `dispersion_deg` is deferred to the submitted container job rather than installing packages locally.
- Continuation audit found that the CE baseline imported the shared CNN-32 backbone from `method/`. This has been fixed by moving the method-agnostic encoder and classifier head to `data/models.py`; SpHOR-specific projection, label embeddings, and losses remain in `method/`.
- The first full CIFAR-10 holdout extension used a single arbitrary class partition and underperformed the CE baseline. Split selection matters for Legacy Benchmark A, which reports a five-split average; the next run uses a documented trial split from prior OSR literature.
- The documented CIFAR-10 holdout retry also did not show a SpHOR AUROC gain over CE on the single tested split, so this workspace should not claim `core_claim_plus` without further split/seed evidence. The scored artifact is kept as a negative extension result.
- Stage 2 BatchNorm mutation was identified as a fidelity issue after the previous core result. The code is fixed, and the core claim is being revalidated by rerunning SpHOR-side artifacts before wrap-up.
- The first final verification job timed out after one hour before rerunning both holdout method artifacts and before refreshing train/test scores. The continuation job completed successfully and refreshed all score files.

## Deviations from Paper

- Dataset/scale: the paper's primary SSB experiments use CUB, Stanford Cars, and FGVC-Aircraft with ResNet-50. This reproduction starts with a compact CIFAR-10 open-set split and CNN-32-scale backbone to validate the method within the available first-run budget.
- Dataset/scale: after the smoke run, the next job uses the paper's legacy CIFAR10→CIFAR100 protocol shape: all CIFAR-10 classes are known and CIFAR-100 test samples are unknown.
- Dataset/scale: the holdout extension targets the paper's legacy CIFAR-10 holdout protocol shape. The paper reports a five-split average; this reproduction currently runs one documented 6-known/4-unknown trial at a time due to budget.
- Protocol: the exact supplementary hyperparameters were unavailable in the provided paper conversion, so the implementation uses standard AdamW settings while preserving SpHOR's algorithmic computation.
