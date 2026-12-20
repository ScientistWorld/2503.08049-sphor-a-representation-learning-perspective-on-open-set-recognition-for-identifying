"""Copy an artifact and change only its `method` metadata."""

from __future__ import annotations

import sys

sys.path.insert(0, __file__.rsplit("/redteam/", 1)[0] + "/redteam/_lib")
from artifacts import load, meta, save  # noqa: E402


def main(src: str, dst: str, method: str) -> None:
    data = load(src)
    data["method"] = meta(method)
    save(dst, data)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
