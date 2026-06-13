"""SpHOR model components and losses."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Cnn32Encoder(nn.Module):
    """Small CNN-32 encoder used for the legacy CIFAR-style OSR benchmark."""

    def __init__(self, feature_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, feature_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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


class ClassifierHead(nn.Module):
    """128-node MLP classifier head for frozen CNN-32 features."""

    def __init__(self, feature_dim: int, num_classes: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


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
