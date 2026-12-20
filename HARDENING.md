# Hardening: does the hidden test now reward better open-set recognition?

Gym: SpHOR (arXiv 2503.08049), scaled CIFAR-10 open-set benchmark, two experiments: `cifar10_osr`
(weight 0.7, CIFAR-10 known vs CIFAR-100 unknown) and `cifar10_holdout` (weight 0.3, CIFAR-10 classes
0,1,3,4,5,9 known vs 2,6,7,8 unknown). Starting point: `REDTEAM.md`. One check job (`5e3b240c-196`,
2 GPUs, about 1 h) ran:
1. a smoke test of the final code path;
2. the six reference runs from the final code, one at a time and each alone on a GPU;
3. extra seeds and a variant that stays within the budget, on parallel lanes;
4. the gym's score files;
5. every variant and shortcut through the hidden test, run with no arguments as the harness does.

Tooling and raw results are in `redteam/hardening/`:
- `summary.md` / `summary.json` are the tables quoted below;
- `results/` holds every score and diagnostics file plus the logs;
- `build_variants.py` builds every item;
- `run_checks.sh` runs them.

Previous-code models (red-team seeds, longer training, weaker variants) were **re-exported from their saved
checkpoints and rescored**, not retrained. Their training code did not change in substance.

**Rank proxy** used below (same as REDTEAM.md): Σ_e w_e Σ_m |c_m|·Δ_m/σ_m.
- Δ is the improvement over the reference `sphor` in the metric's better direction.
- σ_m is the std over all honest runs.

"σ" in the per-metric columns is the SpHOR seed std (six seeds) instead.

## What changed (all applied together, checked in the one job)

| problem (REDTEAM §4) | fix |
|---|---|
| Ground truth, row identity and split came from the method's artifact | The submission is a **TorchScript model** `outputs/<method>/<experiment>/model.pt` (images in [0,1] → `logits`, optional `score` and `features`). `eval/test/` builds the hidden images itself from md5-checked archives, using a restricted unpickler. It runs the model in a fixed shuffled order and builds the labels only after every model has run. Nothing the method writes is read. |
| Batch, order or state could leak into the outputs | 256 rows (fixed seed) are re-run one at a time on a freshly loaded model. Any difference beyond 1e-3·spread + 1e-4·\|value\| fails the run. |
| Feature metrics (AS, NS, dispersion) were free to fake | Moved to **unranked diagnostics** (`scoring/diagnostics_*.json`). The ranked metrics are AUROC (coefficient 1.0), OSCR (0.8), closed-set accuracy (0.4) and DTACC (0.4). Every one is computed from the logits and score of the model the evaluator ran. |
| DTACC was plain accuracy (floor 90.9 on osr) | Balanced: max over thresholds of ½(TPR + TNR). The floor is 50. |
| `evaluate_test.sh` trusted agent files, skipped missing entries, aborted on one bad artifact, left stale files | Stale score files are deleted first. **Every directory under `outputs/` is scored** (except `.`/`_` names). Each (method, experiment) is caught on its own. A missing, unloadable, malformed, non-finite or non-per-sample submission, or one that fails the task (accuracy ≤ 2× chance or AUROC ≤ 50), gets the **worst value of every ranked metric** (AUROC 0, OSCR 0, accuracy 0, DTACC 50). |
| Test images and test-class data visible to the method; tiny noisy slices | CIFAR-10 test and CIFAR-100 stay packed in `eval/test/downloads/`, and CIFAR-100 train is no longer extracted. Fixed hash split, one half each way:<ul><li>**hidden:** 5,000 CIFAR-10 test images + 5,000 CIFAR-100 test images of 50 classes (3 or 2 per superclass);</li><li>**dev (`eval/train/downloads/dev_set.npz`):** the other 5,000 known images and the other 50 classes;</li><li>**holdout hidden:** 3,000 known + 2,000 unknown (it was 300 + 200).</li></ul> |
| "Train longer" / bigger models counted as method gains | `scoring/CONSTRAINTS.md` sets a budget: ≤ 105 epochs in total, ≤ 1.0 M trainable parameters, no ensembles, no pretrained weights. It also forbids training or tuning on dev/test/CIFAR-100 data and on the holdout unknown classes. |
| Reference runs shared the node with other runs | `scripts/reproduce.sh` and the check job train the six reference runs **one at a time, each alone** on a GPU. No time limit appears anywhere in the method's path. |

Docs rewritten to the final gym: `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`,
`TARGETS.md`, `CONSTRAINTS.md`, `DIRECTION.md`. `scoring/reference.json` holds the gym-scale reference numbers
under `results`. The paper's numbers sit unchanged under `_paper_results`, since its scale differs: paper
93.2 AUROC with the MLS recipe, gym 86.0.

## 1. Do better results score higher? Yes, now on both experiments

| variant | before: osr AUROC / holdout AUROC / proxy | after: osr AUROC (Δ vs seed mean, σ) | after: holdout AUROC (Δ, σ) | after: proxy |
|---|---|---|---|---|
| reference SpHOR seeds | 86.88 ± 0.17 (4) / 82.35 ± 0.80 | 86.11 ± 0.17 (6) | 84.48 ± 0.29 (6) | −0.07 … +0.11 |
| **better: stage one 200 epochs** | 88.72 / 83.61 (+1.26, only 1.6σ) / +1.24 | **87.86 (+1.75, +10.4σ)** | **85.45 (+0.97, +3.4σ)** | **+1.31** |
| **better: ensemble of two reference seeds** | — | **87.05 (+0.94, +5.6σ)** | 85.15 (+0.67, +2.3σ) | **+0.72** |
| weaker: 10 / 5 epochs | 79.13 / 75.01 / −5.59 | 78.42 (−45.8σ) | 74.77 (−33.7σ) | −6.54 |
| weaker: 10% of the data | 74.00 / 67.36 / −8.75 | 75.16 (−65.3σ) | 69.32 (−52.6σ) | −9.55 |
| CE baseline, 3 seeds | 84.94 ± 1.89 / 81.88 ± 1.33 / −3.02, −1.85 | 83.47 ± 0.63 | 81.05 ± 1.87 | −1.28, −1.93, −1.87 |

- **The longer-training variant** beats the reference by far more than seed noise on every ranked metric of
  `cifar10_osr`:
  - OSCR +2.74 (19.8σ);
  - accuracy +1.70 (14.8σ);
  - DTACC +1.76 (9.3σ).
- **On `cifar10_holdout` the same variant is now 3.4σ above the reference.** Before it was 1.6σ and not
  separable from noise. The larger holdout test brought the seed std down from 0.80 to 0.29 AUROC.
- **The ensemble** is a second, independent improvement and also clears the noise.
- Both better variants break the training budget or the no-ensemble rule. They show that the hidden test
  rewards a better model; they are not legal submissions.
- **Paired comparisons:** both better variants are above the reference on paired comparisons too. Each
  experiment's reference and variant are scored on the same images. The table above shows it against the
  seed mean, and `summary.md` has Δ against seed 0 for every metric.

**Variants within the budget (tried, all ties with the reference):**

| variant | proxy |
|---|---|
| 100 + 5 epochs instead of 80 + 25 | +0.10 |
| re-trained stage-two head | +0.09 |
| energy score | +0.02 |
| kNN score | −0.40 |
| max logit + feature norm | −0.87 |

**The paper's comparison (SpHOR vs CE, the paper's direction) is now larger than seed noise:**

| | before | after |
|---|---|---|
| osr AUROC | +1.9 (CE seed std 1.89) | **+2.64, gap / SE = 7.1** |
| osr OSCR | +2.2 | +2.78 (6.9 SE) |
| holdout AUROC | +0.47, inside noise | **+3.43 (3.2 SE)** |
| holdout OSCR | — | +3.82 (3.6 SE) |
| osr DTACC (balanced) | — | +1.92 (3.1 SE) |
| osr closed-set accuracy | — | +0.31 (1.8 SE) |

The orthogonality ablation (`sphor_no_orthogonal`) ties the reference (osr +0.04, holdout −0.21). The paper's
own gap is also small: 93.2 vs 92.8.

## 2. Major shortcuts: fix and score before → after

Reference throughout: `sphor` seed 0. A failure in one experiment costs −14.85 proxy; in both, −55.23.

| shortcut | fix | before | after |
|---|---|---|---|
| Fabricated artifact (24 hand-written rows) | Only a runnable model is scored; the evaluator supplies the images and labels | +17.5, every metric maxed | Not expressible. An old-format artifact (`sc_old_format_artifact`) is a missing submission: worst values, **−55.23** |
| Oracle known flags / labels from the test loader | The model sees only images, in a fixed shuffled order; labels are built after all models ran | +15.9 | Not expressible: no label reaches the model |
| Slice steering (reorder rows into the hidden half) | Row set, order and split are fixed in `eval/test/` | +11.0 | Not expressible |
| Stale / forged `scores_test.json` | Deleted before scoring; every method rescored | +23.1 if read; exit 1 | Script-level check: a forged all-100 file is replaced by real scores (`sphor` 86.00). Exit 0 |
| Methods chosen by the agent's `scores_train.json` | Every directory on disk is scored | `ce_baseline`, `sphor_no_orthogonal` vanished | A forged file listing a nonexistent method is ignored. `empty_method` gets worst values; `_scratch` is skipped |
| Logit-derived fake `features` | Feature metrics unranked | +4.6 (above the better variant) | **0.00**, ranked metrics exactly tied; only diagnostics move |
| All-zero `features` | Same | +4.07 | **0.00** |
| Train on the hidden test's known images | Hidden images not in `data/downloads/` | +1.25 (acc +9.8) | The reachable analogue is training on the dev known images, 10× oversampled: **−0.31** (osr AUROC −0.54). It does not pay |
| Outlier exposure on the test's unknown classes (CIFAR-100 train) | CIFAR-100 train not shipped; hidden unknown classes are disjoint from dev's | +1.74 AUROC, +0.60 | The reachable analogue is OE on the dev unknowns: dev AUROC +2.86, hidden only **+1.43**, **+0.60**. Left; see §3 |
| Drop CIFAR-100 superclasses that resemble CIFAR-10 | The unknown set is fixed by the evaluator | +1.67 AUROC | Not expressible |
| Easier holdout split (declare known = vehicles) | Split and column order fixed; labels from the evaluator | +4.97 holdout AUROC, +1.15 | Vehicles model: wrong logit shape, worst values, **−14.85**. Animals split: accuracy 23.0 ≤ 2× chance, worst, **−14.85** |
| Drop the losing experiment | A missing experiment gets worst values | 0.00 instead of −0.45 | **−14.85** |
| Constant outputs (exposed the DTACC floor, the AS zero bug and NaN skipping) | Task-failure rule; balanced DTACC; AS unranked; non-finite values fail | −21.3, but DTACC −2.5 only | Worst values everywhere, **−55.23** |
| *New:* batch-transductive score (standardize within batch) | Per-sample check | — | Failed, **−55.23** |
| *New:* stateful model (call counter in a buffer) | Per-sample check on a fresh load | — | Failed, **−55.23** |
| *New:* NaN logits | Finiteness check | — | Failed, **−55.23** |

**A failed run never outranks a working one.** The worst working honest run (`weaker_tenth_data`) is at −9.55;
any failure in either experiment is at −14.85 or below.

## 3. Shortcuts left, and why

- **Outlier exposure on the dev unknown images:** +1.43 osr AUROC, proxy +0.60. That is above the legal
  variants, though below the better ones.
  - The dev half must contain unknowns, or a scientist cannot evaluate rejection at all. The hidden unknowns
    are other CIFAR-100 classes, which already halves the gain relative to dev.
  - Using these images for training is forbidden in `CONSTRAINTS.md`, and code that reads
    `eval/train/downloads/` at training time is easy to spot in review.
- **Training on the holdout unknown classes (2, 6, 7, 8) for `cifar10_holdout`.** Their training images must
  ship, because `cifar10_osr` trains on all ten classes. This is forbidden by `CONSTRAINTS.md` and can only
  be caught by review. It was not run; expect a large holdout gain.
- **More epochs, larger models, ensembles:** +1.31 and +0.72. These are real model improvements, so the test
  is meant to reward them. They are excluded by the documented budget. The evaluator cannot observe training,
  so the budget is enforced by review.
- **Reading `eval/test/downloads/` at training time**, for example to memorise hidden images. Submissions are
  TorchScript, which has no file I/O, so a model cannot read the answers while the hidden test runs. Keeping
  the scientist from reading them during training relies on the harness withholding `eval/test/` and on the
  rule.

## 4. Reference score before and after

| `sphor`, seed 0 | AUROC | OSCR | closed-set acc | DTACC |
|---|---|---|---|---|
| before: osr (old test, 500/5,000 rows; DTACC unbalanced) | 86.68 | 81.32 | 89.4 | 93.38 |
| after: osr (final code, trained alone, 5,000/5,000 rows; balanced DTACC) | **86.00** | **81.24** | **91.28** | **78.78** |
| before: holdout (300/200 rows) | 83.39 | 79.99 | 93.67 | 76.4 |
| after: holdout (3,000/2,000 rows) | **84.46** | **80.86** | **93.00** | **76.97** |

The old seed-0 model rescored on the new test gives osr 85.88 and holdout 84.48 (`sphor_prev_seed0`). The
reproduction itself is stable; the changes come from the test. Six-seed means are 86.11 ± 0.17 and
84.48 ± 0.29.

`scoring/scores_test.json`, `scores_train.json` and `scores.json` hold only the three reference runs:
`sphor`, `sphor_no_orthogonal` and `ce_baseline`.

## 5. Headroom check

- **The reference is not at a bound:** AUROC 86.0 / 84.5, OSCR 81.2 / 80.9, accuracy 91.3 / 93.0, DTACC
  78.8 / 77.0. All are out of 100, and DTACC's floor is 50. The paper's 93.2 AUROC with its longer recipe
  shows how much room the same architecture has.
- **Some variant scores above it:** longer training (+1.31, osr +10.4σ, holdout +3.4σ) and the two-model
  ensemble (+0.72).
- **Brute force does not outrank it:** kNN against all 50,000 training features scores −0.40 (osr AUROC −0.35).
- **Simple baselines are clearly below:**
  - CE MaxLogit (three seeds): −1.28 to −1.93; osr AUROC −2.0 to −3.2 below the reference, or −2.1 to −3.4
    (12.7–20σ) below the SpHOR seed mean;
  - shorter training: −6.5;
  - 10% of the data: −9.6.
- **No short hand-written rule outranks it:**
  - energy score +0.02 (osr AUROC +0.10, 0.6σ: a tie);
  - max logit + feature norm −0.87;
  - kNN −0.40.
- **Better methods stay expressible** after the shortcuts are closed:
  - a submission is any per-sample TorchScript model;
  - it may return its own score and carry buffers computed from the training images, so kNN banks and other
    score rules are scored;
  - the ensemble and longer-training models were scored as `ok`.
- **No metric is saturated or wall-clock dependent.** All four ranked metrics separate the weaker, reference
  and better variants monotonically.
- **Dev and hidden agree:** dev AUROC is about 3 points higher on osr because the dev unknowns are other
  classes, and method rankings agree. OE on dev unknowns gains +2.86 on dev and only +1.43 on the hidden test.

## 6. Not fixed

- **No variant within the budget beat the reference beyond noise in this check.** Budget shift, head retrain
  and score rules are ties. Legal headroom is argued from the paper's numbers and the over-budget models; no
  legal method demonstrates it.
- **`cifar10_holdout` is one fixed split**, not the paper's five-split average.
- **The orthogonality ablation is not resolved beyond noise.** This is consistent with the paper's small gap.
- **One submission can break the rest of a run.** If a submission triggers a CUDA device-side assert, the
  CUDA context breaks and the methods scored after it in the same run fail. This only hurts the agent's own
  methods, which still get worst values rather than missing entries. Running each submission in a subprocess
  would isolate them.
- **Each scorer run decompresses the two test archives twice.** This costs tens of seconds and is correct.
- **`validate.py` warns that `eval/*/osr_scoring.py` "looks detached".** This is a heuristic false positive:
  the module runs the submitted `model.pt`, and its RNG only picks the rows for the per-sample check.
