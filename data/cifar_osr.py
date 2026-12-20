"""CIFAR-10 training data for the open-set recognition gym.

Only the five CIFAR-10 training batches are available to methods
(``data/downloads/cifar-10-batches-py/``). The test images, the CIFAR-100
unknowns and their labels stay packed in ``eval/test/downloads/`` and are
only read by the scorers.

Experiments:
* ``cifar10_osr``: all ten CIFAR-10 classes are known; logit column j is
  CIFAR-10 class j.
* ``cifar10_holdout``: CIFAR-10 classes (0, 1, 3, 4, 5, 9) are known, in that
  column order; classes 2, 6, 7, 8 are unknown and must not be trained on.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

CIFAR_ROOT = Path("data/downloads/cifar-10-batches-py")
EXPERIMENT_KNOWN_CLASSES = {
    "cifar10_osr": tuple(range(10)),
    "cifar10_holdout": (0, 1, 3, 4, 5, 9),
}
# Per-channel statistics of the CIFAR-10 training images (inputs in [0, 1]).
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def known_classes(experiment: str) -> tuple[int, ...]:
    if experiment not in EXPERIMENT_KNOWN_CLASSES:
        raise ValueError(f"Unknown experiment {experiment!r}; expected one of {sorted(EXPERIMENT_KNOWN_CLASSES)}")
    return EXPERIMENT_KNOWN_CLASSES[experiment]


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/download.sh first.")
    with path.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    data = np.asarray(obj["data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(obj["labels"], dtype=np.int64)
    return data, labels


def load_cifar10_train() -> tuple[np.ndarray, np.ndarray]:
    """All 50,000 CIFAR-10 training images (HWC uint8) and labels."""

    arrays, labels = [], []
    for idx in range(1, 6):
        x, y = _load_batch(CIFAR_ROOT / f"data_batch_{idx}")
        arrays.append(x)
        labels.append(y)
    return np.concatenate(arrays), np.concatenate(labels)


class Cifar10KnownTrain(Dataset):
    """Training images of an experiment's known classes; returns (image, column label)."""

    def __init__(self, experiment: str, transform=None, max_per_class: int | None = None) -> None:
        self.experiment = experiment
        self.known_classes = known_classes(experiment)
        self.transform = transform
        images, labels = load_cifar10_train()
        selected: list[int] = []
        for cls in self.known_classes:
            idx = np.flatnonzero(labels == cls)
            if max_per_class is not None:
                idx = idx[:max_per_class]
            selected.extend(idx.tolist())
        selected = sorted(selected)
        column = {cls: j for j, cls in enumerate(self.known_classes)}
        self.images = images[selected]
        self.labels = np.asarray([column[int(y)] for y in labels[selected]], dtype=np.int64)

    @property
    def num_classes(self) -> int:
        return len(self.known_classes)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])
