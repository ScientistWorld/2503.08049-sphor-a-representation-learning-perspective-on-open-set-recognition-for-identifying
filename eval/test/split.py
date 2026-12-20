"""Fixed test inputs and ground truth for the hidden test (eval/test only).

Everything on the scored side of the comparison is defined here: which images
are scored, which classes count as known, how known classes map to logit
columns, and the labels. The CIFAR archives stay packed in
``eval/test/downloads/`` and are read in memory; nothing here is extracted to
disk.

Split rule (fixed, independent of any submission):

* CIFAR-10 test set: within each class, images are ordered by a salted hash of
  their index. The first half is the development half (exported to
  ``eval/train/downloads/dev_set.npz`` by ``export_dev.py``); the second half
  is scored by the hidden test.
* CIFAR-100 test set (unknowns of ``cifar10_osr``): within each of the 20
  superclasses the five fine classes are ordered by a salted hash; even
  superclasses give 3 classes to the hidden test and 2 to development, odd
  superclasses the reverse, so each side holds 50 classes that cover every
  superclass.
"""

from __future__ import annotations

import hashlib
import io
import pickle
import tarfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

DOWNLOADS = Path("eval/test/downloads")
CIFAR10_ARCHIVE = "cifar-10-python.tar.gz"
CIFAR100_ARCHIVE = "cifar-100-python.tar.gz"
ARCHIVE_MD5 = {
    CIFAR10_ARCHIVE: "c58f30108f718f92721af3b95e74349a",
    CIFAR100_ARCHIVE: "eb9058c3a382ffc7106e4002c42a8d85",
}

SALT = "sphor-osr-gym-split-v2"

# Experiment definitions. Known classes are CIFAR-10 class ids; logit column j
# of a submission corresponds to known_classes[j].
EXPERIMENTS: Dict[str, Dict[str, object]] = {
    "cifar10_osr": {
        "known_classes": tuple(range(10)),
        "unknown_source": "cifar100",
    },
    "cifar10_holdout": {
        "known_classes": (0, 1, 3, 4, 5, 9),
        "unknown_source": "cifar10",
    },
}


class _ArchiveUnpickler(pickle.Unpickler):
    """Only allows the globals a CIFAR python-version batch needs."""

    _ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("_codecs", "encode"),
    }

    def find_class(self, module, name):  # noqa: D401 - pickle hook
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"forbidden global in CIFAR archive: {module}.{name}")
        return super().find_class(module, name)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive(downloads: Path, name: str) -> Path:
    path = Path(downloads) / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run scripts/download.sh first.")
    got = _md5(path)
    if got != ARCHIVE_MD5[name]:
        raise RuntimeError(f"{path} has md5 {got}, expected {ARCHIVE_MD5[name]} (corrupted or replaced archive)")
    return path


def _read_member(archive: Path, suffix: str) -> dict:
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(suffix):
                handle = tar.extractfile(member)
                if handle is None:
                    break
                return _ArchiveUnpickler(io.BytesIO(handle.read()), encoding="latin1").load()
    raise FileNotFoundError(f"{suffix} not found in {archive}")


def _digest(*parts: object) -> str:
    payload = ":".join([SALT, *[str(p) for p in parts]]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cifar10_halves(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (dev_indices, hidden_indices) into the CIFAR-10 test set."""

    dev, hidden = [], []
    for cls in range(10):
        idx = np.flatnonzero(labels == cls).tolist()
        idx.sort(key=lambda i: _digest("cifar10-test", i))
        half = len(idx) // 2
        dev.extend(idx[:half])
        hidden.extend(idx[half:])
    return np.asarray(sorted(dev), dtype=np.int64), np.asarray(sorted(hidden), dtype=np.int64)


def cifar100_class_halves(fine: np.ndarray, coarse: np.ndarray) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Return (dev_classes, hidden_classes) of CIFAR-100 fine labels."""

    fine_to_coarse: Dict[int, int] = {}
    for f, c in zip(fine.tolist(), coarse.tolist()):
        fine_to_coarse[int(f)] = int(c)
    dev, hidden = [], []
    for superclass in range(20):
        members = sorted(
            (f for f, c in fine_to_coarse.items() if c == superclass),
            key=lambda f: _digest("cifar100-class", f),
        )
        n_hidden = 3 if superclass % 2 == 0 else 2
        hidden.extend(members[:n_hidden])
        dev.extend(members[n_hidden:])
    return tuple(sorted(dev)), tuple(sorted(hidden))


def _cifar10_test(downloads: Path) -> Tuple[np.ndarray, np.ndarray]:
    batch = _read_member(_archive(downloads, CIFAR10_ARCHIVE), "cifar-10-batches-py/test_batch")
    images = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    labels = np.asarray(batch["labels"], dtype=np.int64)
    return images, labels


def _cifar100_test(downloads: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch = _read_member(_archive(downloads, CIFAR100_ARCHIVE), "cifar-100-python/test")
    images = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    fine = np.asarray(batch["fine_labels"], dtype=np.int64)
    coarse = np.asarray(batch["coarse_labels"], dtype=np.int64)
    return images, fine, coarse


def build_split(downloads: Path = DOWNLOADS, part: str = "hidden") -> Dict[str, Dict[str, np.ndarray]]:
    """Build the image/label arrays of every experiment for one half.

    Returns ``{experiment: {"images": uint8 [N,3,32,32] RGB, "labels": int64
    (known-class column index, -1 for unknown), "known": bool, "source_class":
    original class id, "source": 0 for CIFAR-10 / 1 for CIFAR-100}}``.
    """

    if part not in {"hidden", "dev"}:
        raise ValueError(part)
    c10_images, c10_labels = _cifar10_test(downloads)
    c100_images, c100_fine, c100_coarse = _cifar100_test(downloads)
    dev_idx, hidden_idx = cifar10_halves(c10_labels)
    dev_classes, hidden_classes = cifar100_class_halves(c100_fine, c100_coarse)
    c10_idx = hidden_idx if part == "hidden" else dev_idx
    c100_classes = hidden_classes if part == "hidden" else dev_classes
    c100_idx = np.flatnonzero(np.isin(c100_fine, np.asarray(c100_classes)))

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for name, spec in EXPERIMENTS.items():
        known_classes = tuple(spec["known_classes"])  # type: ignore[arg-type]
        column = {cls: j for j, cls in enumerate(known_classes)}
        base_labels = c10_labels[c10_idx]
        if spec["unknown_source"] == "cifar100":
            images = np.concatenate([c10_images[c10_idx], c100_images[c100_idx]])
            source_class = np.concatenate([base_labels, c100_fine[c100_idx]])
            source = np.concatenate([np.zeros(len(c10_idx), np.int64), np.ones(len(c100_idx), np.int64)])
            known = np.concatenate([np.ones(len(c10_idx), bool), np.zeros(len(c100_idx), bool)])
            labels = np.concatenate([base_labels, np.full(len(c100_idx), -1, np.int64)])
        else:
            images = c10_images[c10_idx]
            source_class = base_labels
            source = np.zeros(len(c10_idx), np.int64)
            known = np.asarray([int(y) in column for y in base_labels], dtype=bool)
            labels = np.asarray([column.get(int(y), -1) for y in base_labels], dtype=np.int64)
        out[name] = {
            "images": np.ascontiguousarray(images),
            "labels": labels,
            "known": known,
            "source_class": source_class.astype(np.int64),
            "source": source,
        }
    return out


def num_classes(experiment: str) -> int:
    return len(EXPERIMENTS[experiment]["known_classes"])  # type: ignore[arg-type]
