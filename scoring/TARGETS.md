# Evaluation Targets

## Score files

- `bash scripts/evaluate_test.sh` (no arguments): hidden test, every method under `outputs/` →
  `scoring/scores_test.json` (ranked) and `scoring/diagnostics_test.json` (unranked diagnostics, run
  status). This is the only ranked file.
- `bash scripts/evaluate_train.sh` → `scoring/scores_train.json`; `bash scripts/evaluate.sh` →
  `scoring/scores.json`: the same metrics on the development slice, for iterating.

Each method is `outputs/<method>/<experiment>/model.pt` (see `briefing/evaluation.md`). The reference
method is `sphor`; `ce_baseline` and `sphor_no_orthogonal` are scored beside it.

## Primary: cifar10_osr — `auroc` (higher is better)

Known-versus-unknown AUROC of the submitted confidence score: CIFAR-10 test images (known) against
CIFAR-100 test images of held-out classes (unknown). Also ranked: `dtacc` (balanced detection accuracy).

## Constraint: cifar10_osr — `closed_set_acc`, `oscr` (higher is better)

Known-class recognition must not be sacrificed to improve rejection: top-1 accuracy on the known images,
and OSCR, which only credits accepted known images that are also classified correctly.

## Additional setting: cifar10_holdout — `auroc`, `oscr`, `closed_set_acc`, `dtacc`

The same targets when the unknowns are held-out CIFAR-10 classes (2, 6, 7, 8) and the model is trained on
the other six classes.

## Constraints enforced by the scorer

A missing, unloadable, malformed, non-finite or non-per-sample submission, or one at most twice chance
accuracy or at most 50 AUROC, gets the worst value of every ranked metric of that experiment. The training
budget, model scale and data limits in `scoring/CONSTRAINTS.md` are checked by review.
