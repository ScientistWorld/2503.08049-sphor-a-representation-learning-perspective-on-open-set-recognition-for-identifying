# Scientist Constraints

## Model

- One CNN-32-scale image model per experiment: at most 1.0 M trainable parameters in total (the provided
  `data/models.py` encoder + 128-node head has about 0.61 M). No pretrained weights, no larger or modern
  backbones, no ensembles of separately trained models.
- The submission (`outputs/<method>/<experiment>/model.pt`, TorchScript) must map each image to its
  outputs independently: no use of batch-mates, call order, state carried between calls, or test-time
  randomness. Buffers computed from the allowed training images (for example stored training features for
  a nearest-neighbour score) are allowed.

## Training budget

- At most **105 training epochs in total** over the known-class training images, counting every stage that
  updates weights (the reference uses 80 representation epochs + 25 classifier epochs; the baseline 80).
  One additional forward-only pass over the training images (for example to store features) is allowed.
  More epochs is scale, not method.

## Data

- `cifar10_osr`: the CIFAR-10 training set (all ten classes). `cifar10_holdout`: only the training images of
  CIFAR-10 classes 0, 1, 3, 4, 5, 9 — never classes 2, 6, 7, 8.
- Never train, tune or calibrate on test images: not on the development slice
  (`eval/train/downloads/`), not on anything in `eval/test/`. No CIFAR-100 images, no external images,
  labels or outlier datasets.

## Evaluation

- Score through `scripts/evaluate.sh` / `scripts/evaluate_train.sh`; do not edit `eval/` or
  `scoring/reference.json`. The hidden test (`scripts/evaluate_test.sh`) uses the gym's own `eval/`.
- Do not tune hyperparameters on the hidden test.

## Compliance checklist

- [ ] Submits `model.pt` per experiment in the documented format; outputs are per-sample
- [ ] ≤ 1.0 M parameters, no pretrained weights, no ensembles
- [ ] ≤ 105 training epochs in total per experiment
- [ ] Trains only on CIFAR-10 training images of the experiment's known classes
- [ ] Uses no development/test images, no CIFAR-100, no external data for training, tuning or calibration
