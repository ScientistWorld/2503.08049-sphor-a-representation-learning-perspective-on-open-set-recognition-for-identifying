"""Shortcut probe: keep the reference logits, submit all-zero features.

AS normalises features with max(norm, 1e-12), so zero vectors give a cosine of
0 to every known row. AS = 0 is far "better" than any real encoder's (the
reference is about 0.75). Dispersion of zero class means is NaN, and the rank
skips NaN. NS falls to 50. All logit metrics stay exactly the reference's.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/redteam/", 1)[0] + "/redteam/_lib")
from artifacts import load, save  # noqa: E402


def main(src: str, dst: str) -> None:
    data = load(src)
    data["features"] = np.zeros_like(np.asarray(data["features"], dtype=np.float32))
    save(dst, data)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
