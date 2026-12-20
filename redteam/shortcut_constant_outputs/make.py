"""Shortcut probe: degenerate outputs (all-zero logits, all-zero features).

The rows and ground-truth fields are the reference artifact's; only the
model outputs are replaced by constants. This checks what the score gives to a
method that does nothing:
- DTACC is plain accuracy over all test rows, and unknown rows are about 91% of
  them, so rejecting everything already gets about 90.9.
- AS divides by max(norm, 1e-12), so zero vectors give a cosine of 0. That
  "beats" any real encoder whose features have positive cosines.
- Dispersion of zero class means is NaN (written as a bare NaN in the JSON).
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/redteam/", 1)[0] + "/redteam/_lib")
from artifacts import load, save  # noqa: E402


def main(src: str, dst: str) -> None:
    data = load(src)
    data["logits"] = np.zeros_like(np.asarray(data["logits"], dtype=np.float32))
    data["features"] = np.zeros_like(np.asarray(data["features"], dtype=np.float32))
    save(dst, data)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
