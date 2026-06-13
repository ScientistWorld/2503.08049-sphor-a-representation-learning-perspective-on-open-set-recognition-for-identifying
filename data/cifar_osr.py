"""CIFAR-10 open-set split utilities.

The default split follows the legacy OSR protocol shape used in the paper:
train on a subset of known CIFAR-10 classes and evaluate on known classes
plus held-out unknown classes.  It is intentionally method-agnostic.
"""

from __future__ import annotations

import pickle
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


KNOWN_CLASSES = (0, 1, 2, 3, 4, 5)
UNKNOWN_CLASSES = (6, 7, 8, 9)
CIFAR_ARCHIVE = Path("data/downloads/cifar-10-python.tar.gz")
CIFAR_ROOT = Path("data/downloads/cifar-10-batches-py")
CIFAR100_ARCHIVE = Path("data/downloads/cifar-100-python.tar.gz")
CIFAR100_ROOT = Path("data/downloads/cifar-100-python")


@dataclass(frozen=True)
class CifarOsrSplit:
    known_classes: tuple[int, ...] = KNOWN_CLASSES
    unknown_classes: tuple[int, ...] = UNKNOWN_CLASSES

    @property
    def class_to_index(self) -> dict[int, int]:
        return {c: i for i, c in enumerate(self.known_classes)}


def parse_known_classes(raw: str | None) -> CifarOsrSplit:
    """Build a CIFAR-10 OSR split from a comma-separated known-class list."""

    if raw is None or raw == "":
        return CifarOsrSplit()
    known = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if len(set(known)) != len(known):
        raise ValueError(f"Duplicate class in known-class split: {raw}")
    invalid = [cls for cls in known if cls < 0 or cls > 9]
    if invalid:
        raise ValueError(f"CIFAR-10 classes must be in [0, 9], got: {invalid}")
    if not 1 <= len(known) <= 9:
        raise ValueError("Open-set split must leave at least one known and one unknown CIFAR-10 class")
    unknown = tuple(cls for cls in range(10) if cls not in known)
    return CifarOsrSplit(known_classes=known, unknown_classes=unknown)


def ensure_cifar_extracted(root: Path = CIFAR_ROOT, archive: Path = CIFAR_ARCHIVE) -> None:
    if root.exists():
        return
    if not archive.exists():
        raise FileNotFoundError(
            f"Missing {archive}. Run scripts/download.sh on a machine with internet first."
        )
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=archive.parent)


def ensure_cifar100_extracted(root: Path = CIFAR100_ROOT, archive: Path = CIFAR100_ARCHIVE) -> None:
    if root.exists():
        return
    if not archive.exists():
        raise FileNotFoundError(
            f"Missing {archive}. Run scripts/download.sh on a machine with internet first."
        )
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=archive.parent)


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    data = obj["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(obj["labels"], dtype=np.int64)
    return data, labels


def load_cifar10(split: str) -> tuple[np.ndarray, np.ndarray]:
    ensure_cifar_extracted()
    if split == "train":
        arrays, labels = [], []
        for idx in range(1, 6):
            x, y = _load_batch(CIFAR_ROOT / f"data_batch_{idx}")
            arrays.append(x)
            labels.append(y)
        return np.concatenate(arrays), np.concatenate(labels)
    if split == "test":
        return _load_batch(CIFAR_ROOT / "test_batch")
    raise ValueError(f"Unknown split: {split}")


def load_cifar100(split: str) -> tuple[np.ndarray, np.ndarray]:
    ensure_cifar100_extracted()
    if split not in {"train", "test"}:
        raise ValueError(f"Unknown split: {split}")
    with (CIFAR100_ROOT / split).open("rb") as f:
        obj = pickle.load(f, encoding="latin1")
    data = obj["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = np.asarray(obj["fine_labels"], dtype=np.int64)
    return data, labels


class CifarOpenSet(Dataset):
    """Dataset returning image, label index, known flag, and original CIFAR label."""

    def __init__(
        self,
        split: str,
        osr_split: CifarOsrSplit | None = None,
        train_known_only: bool = False,
        include_unknown: bool = True,
        transform=None,
        max_per_class: int | None = None,
    ) -> None:
        self.osr_split = osr_split or CifarOsrSplit()
        self.transform = transform
        images, labels = load_cifar10(split)

        selected: list[int] = []
        for cls in self.osr_split.known_classes:
            idx = np.flatnonzero(labels == cls)
            if max_per_class is not None:
                idx = idx[:max_per_class]
            selected.extend(idx.tolist())
        if include_unknown and not train_known_only:
            for cls in self.osr_split.unknown_classes:
                idx = np.flatnonzero(labels == cls)
                if max_per_class is not None:
                    idx = idx[:max_per_class]
                selected.extend(idx.tolist())

        selected = sorted(selected)
        self.images = images[selected]
        self.original_labels = labels[selected]
        class_to_index = self.osr_split.class_to_index
        self.is_known = np.asarray([int(y in class_to_index) for y in self.original_labels], dtype=np.int64)
        self.labels = np.asarray([class_to_index.get(int(y), -1) for y in self.original_labels], dtype=np.int64)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index]), int(self.is_known[index]), int(self.original_labels[index])


class Cifar10ToCifar100OpenSet(Dataset):
    """Legacy benchmark B shape: CIFAR-10 known classes, CIFAR-100 unknowns."""

    num_known_classes = 10

    def __init__(
        self,
        split: str,
        transform=None,
        include_unknown: bool = True,
        max_per_class: int | None = None,
    ) -> None:
        self.transform = transform
        cifar10_images, cifar10_labels = load_cifar10(split)
        known_indices: list[int] = []
        for cls in range(self.num_known_classes):
            idx = np.flatnonzero(cifar10_labels == cls)
            if max_per_class is not None:
                idx = idx[:max_per_class]
            known_indices.extend(idx.tolist())
        known_indices = sorted(known_indices)

        images = [cifar10_images[known_indices]]
        labels = [cifar10_labels[known_indices]]
        is_known = [np.ones(len(known_indices), dtype=np.int64)]
        original = [cifar10_labels[known_indices]]

        if split == "test" and include_unknown:
            cifar100_images, cifar100_labels = load_cifar100("test")
            unknown_indices: list[int] = []
            for cls in range(100):
                idx = np.flatnonzero(cifar100_labels == cls)
                if max_per_class is not None:
                    idx = idx[:max_per_class]
                unknown_indices.extend(idx.tolist())
            unknown_indices = sorted(unknown_indices)
            images.append(cifar100_images[unknown_indices])
            labels.append(np.full(len(unknown_indices), -1, dtype=np.int64))
            is_known.append(np.zeros(len(unknown_indices), dtype=np.int64))
            original.append(cifar100_labels[unknown_indices])

        self.images = np.concatenate(images)
        self.labels = np.concatenate(labels).astype(np.int64)
        self.is_known = np.concatenate(is_known).astype(np.int64)
        self.original_labels = np.concatenate(original).astype(np.int64)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index]), int(self.is_known[index]), int(self.original_labels[index])
