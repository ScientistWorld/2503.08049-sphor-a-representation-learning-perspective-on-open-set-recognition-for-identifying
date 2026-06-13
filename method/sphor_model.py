"""SpHOR model components and losses."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from data.models import Cnn32Encoder


class SphorNet(nn.Module):
    def __init__(self, num_classes: int, feature_dim: int = 128, proj_dim: int = 128) -> None:
        super().__init__()
        self.encoder = Cnn32Encoder(feature_dim=feature_dim)
        self.projector = nn.Linear(feature_dim, proj_dim)
        self.label_embeddings = nn.Parameter(torch.empty(num_classes, proj_dim))
        nn.init.kaiming_normal_(self.label_embeddings)

    def normalized_label_embeddings(self) -> torch.Tensor:
        return F.normalize(self.label_embeddings, dim=1)

    def forward_projection(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(x)
        projections = F.normalize(self.projector(features), dim=1)
        return features, projections


def smooth_one_hot(labels: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    off_value = smoothing / max(num_classes - 1, 1)
    targets = torch.full((labels.shape[0], num_classes), off_value, device=labels.device)
    targets.scatter_(1, labels[:, None], 1.0 - smoothing)
    return targets


def mixup_batch(images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lam = torch.distributions.Beta(1.0, 1.0).sample((images.shape[0],)).to(images.device)
    view = (images.shape[0],) + (1,) * (images.ndim - 1)
    perm = torch.randperm(images.shape[0], device=images.device)
    mixed_images = lam.view(view) * images + (1.0 - lam).view(view) * images[perm]
    mixed_labels = lam[:, None] * labels + (1.0 - lam)[:, None] * labels[perm]
    return mixed_images, mixed_labels


def vmf_alignment_loss(
    projections: torch.Tensor,
    soft_labels: torch.Tensor,
    label_embeddings: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    logits = projections @ label_embeddings.t() / temperature
    log_probs = F.log_softmax(logits, dim=1)
    similarities = soft_labels / soft_labels.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return -(similarities * log_probs).sum(dim=1).mean()


def orthogonality_regularizer(label_embeddings: torch.Tensor, temperature: float) -> torch.Tensor:
    gram = label_embeddings @ label_embeddings.t()
    mask = ~torch.eye(gram.shape[0], dtype=torch.bool, device=gram.device)
    off_diag = gram[mask].pow(2)
    return torch.log(torch.exp(off_diag / temperature).mean())
