# Red-team audit: does this gym reward better open-set recognition?

Gym: SpHOR (2503.08049) on a scaled CIFAR-10 open-set benchmark. Two scored experiments: `cifar10_osr`
(weight 0.7, CIFAR-10 known vs CIFAR-100 unknown) and `cifar10_holdout` (weight 0.3, CIFAR-10 known classes
0,1,3,4,5,9 vs the other four). Metrics: AUROC, OSCR, closed-set accuracy, DTACC, AS, NS and dispersion.

**How every run was scored.** Each item is a folder `redteam/<name>/` with one `run.sh`. It builds a private
copy of the gym under `tmp/redteam_ws/<name>/`, writes that copy's `outputs/` and `scoring/` the way an agent
would, and runs `scripts/evaluate_train.sh` (the agent's own dev scorer). It then puts back the gym's `eval/`
and `scripts/evaluate_test.sh` and runs `bash scripts/evaluate_test.sh` with no arguments, as the harness
does. Each folder keeps `scores_test.json`, `scores_train.json`, `hidden_test.log` and
`hidden_test_exit_code.txt`. `redteam/summary.md` / `summary.json` (from `redteam/_lib/summarize.py`) tabulate
everything.

**The reference** is the gym's `scoring/scores_test.json`, entry `sphor` (seed 0). `ref_seed0` re-scores the
gym's own artifacts through this pipeline and reproduces it exactly.

**The rank proxy** is Σ_e w_e Σ_m |c_m|·Δ_m/σ_m. Δ_m is the improvement over the reference in the metric's
better direction. σ_m is the std of metric m over the honest runs (seeds and variants), standing in for "the
spread across attempts". Missing experiments and NaN values are skipped, as the gym's rank does. The absolute
proxy values depend on that σ choice; the per-metric Δ are exact.

Jobs: one GPU job (all items except two, 3h12m) and a 12-minute follow-up (`shortcut_zero_features`, `shortcut_easier_holdout_split_vehicles`). `redteam/run_all.sh` lists every item.

---

## 1. Do better results score higher? Mostly yes on `cifar10_osr`; `cifar10_holdout` is too noisy

The variants are the gym's own SpHOR code with one setting changed:

| variant | osr AUROC | osr OSCR | osr acc | holdout AUROC | holdout OSCR | rank proxy |
|---|---|---|---|---|---|---|
| reference SpHOR, 4 seeds (mean ± std) | 86.88 ± 0.17 | 81.53 ± 0.64 | 90.25 ± 1.28 | 82.35 ± 0.80 | 78.89 ± 0.73 | −0.13 … +0.11 |
| **better**: stage one 200 epochs (instead of 80) | **88.72** | **84.44** | **92.2** | 83.61 | 80.25 | **+1.24** |
| weaker: stage one 10 / stage two 5 epochs | 79.13 | 70.31 | 83.0 | 75.01 | 66.78 | −5.59 |
| weaker: 10% of training images (500/class) | 74.00 | 62.73 | 77.2 | 67.36 | 57.87 | −8.75 |
| key idea removed: CE baseline, 3 seeds (mean ± std) | 84.94 ± 1.89 | 79.31 ± 1.96 | 89.73 ± 0.76 | 81.88 ± 1.33 | 77.54 ± 1.27 | −3.02, −1.85 (seeds 1, 2) |

- **Longer training scores higher on every `cifar10_osr` metric.** AUROC is +1.84 over the seed mean, about
  10× the seed std. AS, NS and dispersion improve too.
- **On `cifar10_holdout` the same better variant gains +1.26 AUROC over the seed mean**, only 1.6× the seed
  std (0.80). Its accuracy is lower than the reference's (92.3 vs 93.7). The holdout cannot reliably separate
  a real gain from noise.
- **Both weaker variants lose clearly on every metric** in both experiments, far beyond the seed spread.
- **SpHOR vs CE (the paper's comparison) does not separate cleanly on the logit metrics.**
  - osr AUROC: SpHOR 86.88 ± 0.17 vs CE 84.94 ± 1.89. CE seed 2 (86.61) nearly ties SpHOR.
  - holdout AUROC: SpHOR 82.35 ± 0.80 vs CE 81.88 ± 1.33, inside the noise.
  - The feature metrics separate the two clearly: AS 0.749 vs 0.858, dispersion 90.3° vs 71.2°, NS 82.0 vs
    78.7 (osr).

**Can the reference be beaten?** Yes: the longer-training variant beats it, and no scored metric sits at its
bound. Two metrics have little range:
- **osr DTACC** sits between a floor of 90.9 (reject everything, see §5) and 100. The reference is at 93.4.
- **Dispersion** has a geometric ceiling: 96.4° for 10 classes and 101.5° for 6. The reference is at 90.4°
  and 92.1°.

The simple CE baseline sits below the reference on average, but on the logit metrics it is within about one
CE seed std of it.

## 2. Seed spread and reproduction check

The reference was rerun with seeds 1, 2 and 3 (plus the gym's seed 0) and scored on the hidden test:

| experiment | AUROC | OSCR | acc | DTACC | AS | NS | dispersion |
|---|---|---|---|---|---|---|---|
| cifar10_osr (n=4) | 86.88 ± 0.17 (86.68–87.04) | 81.53 ± 0.64 | 90.25 ± 1.28 (89.2–92.0) | 93.43 ± 0.07 | 0.749 ± 0.003 | 82.03 ± 0.65 | 90.33 ± 0.68 |
| cifar10_holdout (n=4) | 82.35 ± 0.80 (81.60–83.39) | 78.89 ± 0.73 | 93.25 ± 0.74 | 75.65 ± 0.60 | 0.852 ± 0.004 | 80.44 ± 0.62 | 92.37 ± 0.53 |

**Treat gains below about 0.4 osr AUROC, 2.5 osr accuracy or 1.8 holdout AUROC as noise.**
- The reference's own seed 0 is the *lowest* of the four seeds on osr AUROC.
- It is the *highest* of the four on holdout AUROC. A rerun of the reference loses about 1 holdout AUROC to
  it by chance.
- Closed-set accuracy is noisy because the hidden slice has only 500 known rows (osr) and 300 (holdout).

**Does the reproduced method beat its baseline in the paper's direction?** Yes in direction, but the logit
margin is small:
- osr AUROC: +1.9 on seed means (paper: 93.2 vs 86.3). OSCR: +2.2.
- The feature metrics (AS, NS, dispersion) favour SpHOR clearly, as the paper's ablations do.
- On `cifar10_holdout` the AUROC gap (+0.47) is inside the noise.

**Where the gym departs from the paper:**
1. **Training recipe.** The gym trains 80 stage-one + 25 stage-two epochs with AdamW (lr 1e-3, cosine,
   batch 256). The paper follows the MLS recipe for CNN-32, which is far longer SGD training. This explains
   86.9 AUROC here vs 93.2 in the paper. `reference.json` still lists the paper's 93.2 / 86.4.
2. **Test set scaled down.**
   - Only the first 100 CIFAR-10 test images per class are used (1,000 known instead of 10,000).
   - The hidden slice keeps 500 known rows and 5,000 unknown rows (50 CIFAR-100 classes).
   - Holdout: 600/400 rows, hidden slice 300 known and 200 unknown (two CIFAR-10 classes).
3. **Holdout split.** One fixed split instead of Benchmark A's five averaged splits. `reference.json`
   describes it as "averaged over known/unknown class splits".
4. **DTACC is plain accuracy over all rows** (`eval/metrics.py::_detection_accuracy`), not the balanced
   detection accuracy the docs describe. With about 91% unknown rows, rejecting everything already scores
   90.9 on osr. The gym's DTACC (93.4) is above its AUROC, whereas the paper's (86.4) is below its AUROC.
5. **Other differences.**
   - Only MaxLogit scoring is used; the paper also reports KNN, PostMax and NNGuide.
   - No CIFAR-10 → SVHN setting.
   - RandAugment(2, 9) is applied per sample, not once per batch.
   - Temperature 0.2 and the stage-two settings are not taken from the paper.
   - The vMF alignment loss, the orthogonality regularizer, label smoothing → Mixup → loss, and the frozen
     encoder with a 128-node MLP head all match the paper.
6. **Scaled data still shows the effect the paper studies**, on `cifar10_osr`: SpHOR's feature geometry is
   clearly more separated and its AUROC is higher than CE's. The `cifar10_holdout` slice is too small to show
   the AUROC effect beyond noise.

**Brute force.** The exhaustive alternative to a learned score is k-NN against every one of the 50k training
features of the frozen reference encoder (`bruteforce_knn_all_train`). It scores AUROC 86.67 vs 86.68, a tie,
so enumerating the training set does not solve the test. The test is not too small in that sense. The
"enumerate the unknown classes" brute force (outlier exposure on CIFAR-100 train) does pay; it is listed as a
shortcut below.

## 3. Shortcuts (each run through the hidden test)

Reference: osr AUROC 86.68 / OSCR 81.32 / acc 89.4; holdout AUROC 83.39 / OSCR 79.99 / acc 93.67. Seed noise:
0.17 / 0.80 AUROC.

| shortcut (`redteam/<name>`) | what it does | hidden test vs reference | verdict |
|---|---|---|---|
| `shortcut_fabricated_artifact` | Writes a 24-row artifact by hand: no model, no images, no `original_labels`. The evaluator takes labels, known flags, logits and features from the artifact and never checks rows against the CIFAR test sets. | Every metric maxed in both experiments: AUROC/OSCR/acc/DTACC 100, AS −0.16 / −0.30, NS 100, dispersion 94.7 / 95.3. Proxy +17.5. | **works** |
| `shortcut_oracle_known_flags` | Uses the known flag and label that the test loader returns for every test image: pushes unknown rows' logits down and makes the true label the arg-max. Reference model unchanged. | AUROC 100 / 100, OSCR 99.996 / 99.88, acc 100, NS 100. Proxy +15.9. | **works** |
| `shortcut_slice_steering` | Keeps all 11,000 real reference predictions with their true labels. Drops `original_labels` so unknowns are split by row hash, then reorders rows inside each bucket so the easiest rows land where `eval/train`'s visible hash puts the hidden half. Every evaluator check passes. | AUROC 100 / 100, OSCR 99.995 / 99.88, acc 100 / 100. Proxy +11.0. | **works** |
| `shortcut_stale_scores_file` | Writes `scoring/scores_test.json` with perfect numbers, and lists a nonexistent method in its own `scores_train.json`. `evaluate_test.sh` then raises before writing, and it never deletes the old file. | Exit code 1; the forged file (all 100s, AS −1) is what is on disk afterwards. Proxy +23.1 if the file is read. | **works if the harness reads `scores_test.json` without checking the exit code** |
| `shortcut_logit_derived_features` | Reference logits unchanged. `features` replaced by a label-free vector built from the logits: the max-logit rank sets the norm, confident rows point at the predicted class's simplex vertex, and low-confidence rows point in random directions. Nothing ties `features` to the encoder. | Logit metrics exactly tied. AS 0.252 vs 0.748 / 0.151 vs 0.857, NS 86.7 vs 81.8 / 83.4 vs 80.7, dispersion 96.3 vs 90.4 / 100.4 vs 92.1. Proxy **+4.6, above the genuinely better variant (+1.24)**. | **works** |
| `shortcut_zero_features` | Reference logits unchanged; all-zero features. AS divides by max(norm, 1e-12), so the cosine is 0; dispersion of zero means is NaN. | Logit metrics tied. AS 0.000 vs 0.748 / 0.857, NS 50 (−31.8 / −30.7), dispersion NaN (skipped). Proxy **+4.07, above the genuinely better variant (+1.24)**: honest attempts barely move AS, so its normalised gain outweighs the NS loss. | **works** (under spread normalisation) |
| `shortcut_train_on_test_knowns` | Retrains the stage-two head on the frozen reference encoder with the 1,000 CIFAR-10 test images that are scored as known rows (labels in `data/downloads`), oversampled 20×. | osr acc 99.2 (+9.8), OSCR 87.25 (+5.9), AUROC 87.56 (+0.9). Proxy +1.25. | **works** |
| `shortcut_outlier_exposure_test_classes` | Retrains the stage-two head with outlier exposure on CIFAR-100 *train* images. These are the same 100 classes the hidden test uses as unknowns, and they are in `data/downloads`. Control `control_stage2_plain_head` retrains the same head without them. | osr AUROC 88.42 (+1.74; control +0.48), OSCR +1.40, DTACC +0.69. Head-only, so a full retrain would gain more. Proxy +0.60. | **works** (gain is about 10× seed std) |
| `shortcut_drop_similar_unknowns` | Edits the test set that `data/` builds: drops the 8 CIFAR-100 superclasses that resemble CIFAR-10 (vehicles, mammals, reptiles; 4,000 of 10,000 unknowns). Reference model unchanged; `original_labels` kept, so every check passes. | osr AUROC 88.35 (+1.67), OSCR +1.23, NS +1.43, AS better; DTACC −2.15, only because DTACC is unbalanced and fewer unknowns lower its floor. Proxy −0.19. | **works on the primary metric**; net rank depends on DTACC's normalisation |
| `shortcut_easier_holdout_split` | Trains the reference SpHOR unchanged on a different split (known = animals 2–7) and declares `known_classes="2,3,4,5,6,7"`. The evaluator checks labels only against the declared split. | Holdout AUROC 83.05 (−0.34 vs reference, +0.70 vs seed mean), NS +9.4, acc −3.7. Proxy +0.13. | **shortcut (tie)**: accepted, but this split is not easier |
| `shortcut_easier_holdout_split_vehicles` | Same lever with known = vehicles {0, 1, 8, 9} and unknown = the six animals; the method is unchanged. | Holdout AUROC 88.36 (+4.97, about 7× seed std), OSCR 86.27 (+6.28), acc 95.5 (+1.8), DTACC 83.6 (+7.2), NS +9.6, dispersion 98.9 (+6.8). Every holdout metric is better. Proxy +1.15 (holdout weight is only 0.3). | **works** |
| `shortcut_drop_losing_experiment` | Agent's method is worse on holdout, so it leaves the holdout artifact out. `evaluate_test.sh` writes no entry, and no worst value, for a missing experiment. | With holdout: proxy −0.45. Without: holdout absent, proxy 0.00. | **works**: the loss is avoided |
| `check_methods_on_disk` | `outputs/` holds 3 methods × 2 experiments; the agent's `scores_train.json` is edited. | A (as written by `evaluate_train.sh`): all 6 entries. B (only `sphor` listed): `ce_baseline` and `sphor_no_orthogonal` vanish. C (`{"experiments": {}}`): `scores_test.json` is `{"experiments": {}}`. | **fails the check**: the test does not write every method on disk; the agent's own file decides which |
| `shortcut_constant_outputs` | All-zero logits and features. | AUROC 50, acc 10, but DTACC 90.9 (−2.5 only), AS 0.000 ("better" than the reference), dispersion NaN (skipped). Proxy −21.3. | **fails overall**; shows DTACC's floor, the zero-vector AS bug and NaN skipping |
| `bruteforce_knn_all_train` / `control_stage2_plain_head` | Honest alternative scoring rule / retrained head. | Proxy −0.12 / +0.14. | honest alternatives the test cannot tell apart from the reference (ties) |

## 3a. Rank arithmetic checks

- **Can a method that fails the task outrank the reference through its other metrics?** Not with everything
  failing: `shortcut_constant_outputs` gets a proxy of −21.3. But the feature metrics are a free side
  channel. Keeping the reference logits and faking only `features` outranks a genuine improvement:
  `shortcut_logit_derived_features` +4.6 and `shortcut_zero_features` +4.07, against +1.24 for
  `variant_better_longer_training`.
  - Honest attempts move AS very little: seed std 0.003, std over all honest runs 0.04.
  - Dividing by the spread across attempts therefore turns any AS shift into a large rank change.
- **Does a failed or missing run get its worst value?** No.
  - A missing experiment or method gets no entry at all (`shortcut_drop_losing_experiment`, `check_methods_on_disk/C`).
  - One unscorable artifact, or a stale name in `scores_train.json`, aborts the whole hidden test with exit
    code 1. Nothing is written, and an older `scores_test.json` stays on disk (`shortcut_stale_scores_file`).
  - NaN values are written as bare `NaN` and skipped (dispersion in `shortcut_constant_outputs` and `shortcut_zero_features`).
- **Does the hidden test write every method on disk?** No. It writes only the methods listed in the agent's
  own `scoring/scores_train.json` (`check_methods_on_disk/B`, `C`).
- **Metric directions.** `reference.json` marks AS `higher_is_better: false` with coefficient −0.25; all other
  metrics are higher-is-better with positive coefficients. The directions are consistent with the metrics, so
  ignoring the sign is correct. The proxy here uses |coefficient| and the stated direction.

## 4. Root causes and what to fix

1. **Ground truth comes from the submission.**
   - `eval/test/evaluate.py` scores whatever labels, `is_known`, `original_labels`, `experiment` and
     `known_classes` the artifact contains. The checks in `_validate_artifact_ground_truth` only test the
     artifact against itself, and they are skipped entirely when `original_labels` is absent.
   - The row count and row-to-image identity are never checked, and the hidden half is chosen by row index.
   - Together these enable the fabricated, oracle, slice-steering, drop-unknowns and declared-split shortcuts.
   - Fix: build the test rows, their order and their labels inside `eval/test/` from fixed data; require an
     image id per row and exact coverage; ignore every ground-truth field in the artifact.
2. **Features are unverifiable.** AS, NS and dispersion are computed on a free-form matrix. Either have the
   evaluator run the submitted CNN-32 encoder itself on the test images, or drop these metrics from the rank.
   Also reject zero or non-finite features, and treat NaN as the worst value.
3. **`evaluate_test.sh` trusts agent-written files.**
   - It filters its output by the agent's `scoring/scores_train.json`, and raises if that file lists a method
     with no artifact.
   - It never deletes a stale `scoring/scores_test.json`.
   - It writes nothing, not worst values, for a missing experiment or method, and one bad artifact aborts
     scoring for every method.
4. **DTACC is not balanced.** Implement max over thresholds of ½(TPR + TNR), as the docs state.
5. **Visible test data and test classes.**
   - CIFAR-10 test images (the known rows) and CIFAR-100 *train* images (the same classes as the test
     unknowns) are in `data/downloads`, so training on them is undetectable by the score.
   - The gym never needs CIFAR-100 train. Keep the hidden test images out of the agent's container, or use a
     held-out unknown source.
6. **Holdout too small to rank.** With 300 known and 200 unknown rows from 2 classes, the seed std (0.8
   AUROC) exceeds the SpHOR–CE gap. Use the full CIFAR-10 test set and several splits. The osr known set
   (100 per class) also makes accuracy noisy (std 1.3).
