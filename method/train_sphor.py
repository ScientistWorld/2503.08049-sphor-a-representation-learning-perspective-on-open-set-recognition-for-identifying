#!/usr/bin/env python3
"""Train SpHOR (scaled CNN-32 legacy benchmark) and write a scorer submission.

Stage one: RandAugment -> label smoothing -> Mixup; the original and mixed
batches are encoded, projected, L2-normalized and aligned to learnable unit
label embeddings with the soft-label vMF alignment loss, plus the
orthogonality regularizer on the label embeddings.
Stage two: projector and label embeddings are discarded; the encoder is frozen
(eval mode) and a 128-node MLP classifier is trained with cross-entropy on its
unnormalized features of RandAugment-ed training images.

Outputs in --output-dir (conventionally outputs/<method>/<experiment>/):
  model.pt        TorchScript submission scored by scripts/evaluate*.sh
  checkpoint.pt   encoder / projector / label embeddings / classifier weights
  run_config.json the arguments
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data.cifar_osr import CIFAR10_MEAN, CIFAR10_STD, Cifar10KnownTrain, EXPERIMENT_KNOWN_CLASSES
from data.models import ClassifierHead
from data.submission import export_submission
from method.sphor_model import (
    SphorNet,
    mixup_batch,
    orthogonality_regularizer,
    smooth_one_hot,
    vmf_alignment_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/sphor/cifar10_osr")
    parser.add_argument("--method-name", default="sphor")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENT_KNOWN_CLASSES), default="cifar10_osr")
    parser.add_argument("--stage1-epochs", type=int, default=80)
    parser.add_argument("--stage2-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-train-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda:0 (default: cuda if available)")
    parser.add_argument("--no-orthogonal", action="store_true")
    parser.add_argument("--no-mixup", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_transform():
    return transforms.Compose(
        [
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )


def train_stage_one(model: SphorNet, loader: DataLoader, args: argparse.Namespace, device: torch.device) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.stage1_epochs, 1))
    num_classes = args.num_classes
    for epoch in range(args.stage1_epochs):
        total = 0.0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            soft = smooth_one_hot(labels, num_classes, args.label_smoothing)
            all_images, all_soft = images, soft
            if not args.no_mixup:
                mixed_images, mixed_soft = mixup_batch(images, soft)
                all_images = torch.cat([images, mixed_images], dim=0)
                all_soft = torch.cat([soft, mixed_soft], dim=0)
            _, projections = model.forward_projection(all_images)
            mu = model.normalized_label_embeddings()
            loss = vmf_alignment_loss(projections, all_soft, mu, args.temperature)
            if not args.no_orthogonal:
                loss = loss + orthogonality_regularizer(mu, args.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * all_images.shape[0]
        scheduler.step()
        print(f"stage1 epoch={epoch + 1}/{args.stage1_epochs} loss={total / max(len(loader.dataset), 1):.4f}", flush=True)


def train_stage_two(model: SphorNet, loader: DataLoader, args: argparse.Namespace, device: torch.device) -> ClassifierHead:
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    # Stage two trains only the classifier on frozen unnormalized features.
    # Keep BatchNorm running statistics fixed as part of the frozen encoder.
    model.encoder.eval()
    classifier = ClassifierHead(feature_dim=128, num_classes=args.num_classes).to(device)
    opt = torch.optim.AdamW(classifier.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.stage2_epochs, 1))
    ce = nn.CrossEntropyLoss()
    for epoch in range(args.stage2_epochs):
        classifier.train()
        total = 0.0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad():
                model.encoder.eval()
                features = model.encoder(images)
            logits = classifier(features)
            loss = ce(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * images.shape[0]
        scheduler.step()
        print(f"stage2 epoch={epoch + 1}/{args.stage2_epochs} loss={total / max(len(loader.dataset), 1):.4f}", flush=True)
    return classifier


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = Cifar10KnownTrain(args.experiment, transform=train_transform(), max_per_class=args.max_train_per_class)
    args.num_classes = train_data.num_classes
    loader_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    # One shuffled loader over the RandAugment-ed training images serves both stages.
    loader = DataLoader(train_data, **loader_kwargs)

    model = SphorNet(num_classes=args.num_classes).to(device)
    train_stage_one(model, loader, args, device)
    classifier = train_stage_two(model, loader, args, device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["stage2_encoder_eval_mode"] = True
    config["known_classes"] = list(train_data.known_classes)
    torch.save(
        {
            "encoder": model.encoder.state_dict(),
            "projector": model.projector.state_dict(),
            "label_embeddings": model.label_embeddings.detach().cpu(),
            "normalized_label_embeddings": model.normalized_label_embeddings().detach().cpu(),
            "classifier": classifier.state_dict(),
            "args": config,
        },
        output_dir / "checkpoint.pt",
    )
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    model.eval()
    classifier.eval()
    export_submission(model.encoder, classifier, output_dir / "model.pt")
    print(f"wrote {output_dir / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
