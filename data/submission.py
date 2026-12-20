"""Package a trained encoder + classifier as a scorer submission (method-agnostic).

The scorers load ``outputs/<method>/<experiment>/model.pt`` with
``torch.jit.load`` and call it on float32 [B, 3, 32, 32] RGB images in [0, 1].
This wrapper applies the training normalization, runs the encoder and the
classifier head, and returns the logits, a confidence score (max logit unless
another scoring module is given) and the encoder features.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Sequence

import torch
from torch import nn

from data.cifar_osr import CIFAR10_MEAN, CIFAR10_STD


class OsrSubmission(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        head: nn.Module,
        mean: Sequence[float] = CIFAR10_MEAN,
        std: Sequence[float] = CIFAR10_STD,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.register_buffer("mean", torch.tensor(list(mean), dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(list(std), dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = (x - self.mean) / self.std
        features = self.encoder(z)
        logits = self.head(features)
        return {"logits": logits, "score": torch.amax(logits, dim=1), "features": features}


def save_scripted(module: nn.Module, path: Path, check_input: torch.Tensor | None = None) -> Path:
    """Script ``module`` on CPU, save it, reload it and check it reproduces the eager outputs."""

    module = copy.deepcopy(module).cpu().eval()
    scripted = torch.jit.script(module)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    scripted.save(str(tmp))
    reloaded = torch.jit.load(str(tmp), map_location="cpu").eval()
    x = check_input if check_input is not None else torch.rand(8, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        eager = module(x)
        loaded = reloaded(x)
    for key in eager:
        if not torch.allclose(eager[key], loaded[key], atol=1e-5, rtol=1e-4, equal_nan=True):
            raise RuntimeError(f"scripted submission disagrees with the eager module on {key!r}")
    tmp.replace(path)
    return path


def export_submission(encoder: nn.Module, head: nn.Module, path: Path) -> Path:
    """Save encoder + head (frozen, eval mode) as ``path`` (TorchScript)."""

    return save_scripted(OsrSubmission(copy.deepcopy(encoder), copy.deepcopy(head)), path)
