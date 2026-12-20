"""Export the development half of the test data for ``scripts/evaluate_train.sh``.

Writes ``eval/train/downloads/dev_set.npz`` holding only the development half
defined in ``eval/test/split.py`` (the other half of the CIFAR-10 test images
and the other 50 CIFAR-100 classes are scored by the hidden test and never
leave the packed archives). Called by ``scripts/download.sh``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from eval.test import split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads", default=str(split.DOWNLOADS))
    parser.add_argument("--output", default="eval/train/downloads/dev_set.npz")
    args = parser.parse_args()

    dev = split.build_split(Path(args.downloads), "dev")
    hidden = split.build_split(Path(args.downloads), "hidden")
    payload = {}
    for exp, arrays in dev.items():
        # Sanity: the halves are disjoint by index; report byte-identical images
        # (the CIFAR test sets contain a few exact duplicates of each other).
        dev_keys = {a.tobytes() for a in arrays["images"]}
        overlap = sum(a.tobytes() in dev_keys for a in hidden[exp]["images"])
        print(f"[export_dev] {exp}: {overlap} hidden image(s) are byte-identical to a development image")
        for key in ("images", "labels", "known", "source_class", "source"):
            payload[f"{exp}__{key}"] = arrays[key]
        payload[f"{exp}__known_classes"] = np.asarray(split.EXPERIMENTS[exp]["known_classes"], dtype=np.int64)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(out)
    for exp, arrays in dev.items():
        known = arrays["known"]
        print(f"[export_dev] {exp}: {int(known.sum())} known + {int((~known).sum())} unknown rows -> {out}")


if __name__ == "__main__":
    main()
