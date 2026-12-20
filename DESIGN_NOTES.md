# Train/Test Evaluation Design Notes (final, after hardening)

See `HARDENING.md` for the audit that motivated this design and the check results.

- **Submission:** `outputs/<method>/<experiment>/model.pt`, a TorchScript module.
  - Input: float32 `[B,3,32,32]` RGB in [0,1].
  - Output: dict with `logits [B,C]`, plus optional `score [B]` (higher = known) and optional
    `features [B,D]`.
- **The evaluator runs the model itself.** `eval/train/` (dev half) and `eval/test/` (hidden half) share no
  code; `eval/train/osr_scoring.py` is a copy.
  - Fixed shuffled order, batch 250, TF32 off.
  - 256 rows are re-run one at a time on a fresh load (per-sample check).
- **Ground truth is built only in `eval/test/split.py`**, from the md5-checked, still-packed archives in
  `eval/test/downloads/`.
  - Fixed hash split (salt `sphor-osr-gym-split-v2`).
  - CIFAR-10 test: half of each class goes to each side.
  - CIFAR-100 test: 50 classes to each side, balanced within superclasses.
  - `eval/test/export_dev.py` writes only the dev half to `eval/train/downloads/dev_set.npz`.
- **Ranked:** AUROC, OSCR, closed-set accuracy, balanced DTACC. AS/NS/dispersion are unranked diagnostics.
- **Failure:** every directory under `outputs/` (except `.`/`_` names) is scored. A failure or task failure
  gets the worst value of every ranked metric, and stale score files are deleted first.
