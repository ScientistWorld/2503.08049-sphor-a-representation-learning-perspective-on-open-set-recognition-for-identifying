#!/usr/bin/env python3
"""Closed-set cross-entropy baseline for the same CIFAR-10 OSR split."""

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

from data.cifar_osr import Cifar10ToCifar100OpenSet, CifarOpenSet, parse_known_classes
from data.models import ClassifierHead, Cnn32Encoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/ce_cifar10_osr")
    parser.add_argument("--dataset", choices=["cifar10_cifar100", "cifar10_holdout"], default="cifar10_cifar100")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train-per-class", type=int, default=1000)
    parser.add_argument("--max-test-per-class", type=int, default=500)
    parser.add_argument(
        "--known-classes",
        default=None,
        help="Comma-separated CIFAR-10 known classes for cifar10_holdout; unknowns are the complement.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_transforms(train: bool):
    ops = []
    if train:
        ops.extend([transforms.RandAugment(num_ops=2, magnitude=9), transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
    ops.extend([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
    return transforms.Compose(ops)


@torch.no_grad()
def save_artifacts(
    encoder,
    classifier,
    loader,
    output_dir: Path,
    device: torch.device,
    dataset: str,
    known_classes: str | None,
) -> None:
    encoder.eval()
    classifier.eval()
    features, logits, labels, known, original = [], [], [], [], []
    for images, y, is_known, original_y in loader:
        f = encoder(images.to(device))
        out = classifier(f)
        features.append(f.cpu())
        logits.append(out.cpu())
        labels.append(y)
        known.append(is_known)
        original.append(original_y)
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment = "cifar10_osr" if dataset == "cifar10_cifar100" else "cifar10_holdout"
    np.savez(
        output_dir / "cifar10_osr_ce_baseline.npz",
        logits=torch.cat(logits).numpy(),
        labels=torch.cat(labels).numpy(),
        is_known=torch.cat(known).numpy(),
        features=torch.cat(features).numpy(),
        original_labels=torch.cat(original).numpy(),
        experiment=np.asarray(experiment, dtype=object),
        method=np.asarray("ce_baseline", dtype=object),
        known_classes=np.asarray(known_classes or "default", dtype=object),
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset == "cifar10_cifar100":
        train_data = Cifar10ToCifar100OpenSet(
            "train", transform=make_transforms(True), include_unknown=False, max_per_class=args.max_train_per_class
        )
        test_data = Cifar10ToCifar100OpenSet(
            "test", transform=make_transforms(False), include_unknown=True, max_per_class=args.max_test_per_class
        )
        num_classes = Cifar10ToCifar100OpenSet.num_known_classes
    else:
        osr_split = parse_known_classes(args.known_classes)
        train_data = CifarOpenSet(
            "train",
            osr_split=osr_split,
            train_known_only=True,
            transform=make_transforms(True),
            max_per_class=args.max_train_per_class,
        )
        test_data = CifarOpenSet(
            "test",
            osr_split=osr_split,
            include_unknown=True,
            transform=make_transforms(False),
            max_per_class=args.max_test_per_class,
        )
        num_classes = len(osr_split.known_classes)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    encoder = Cnn32Encoder().to(device)
    classifier = ClassifierHead(128, num_classes).to(device)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(classifier.parameters()), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    for epoch in range(args.epochs):
        encoder.train()
        classifier.train()
        total = 0.0
        for images, labels, is_known, _ in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = classifier(encoder(images))
            loss = ce(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * images.shape[0]
        scheduler.step()
        print(f"baseline epoch={epoch + 1}/{args.epochs} loss={total / len(train_data):.4f}", flush=True)
    output_dir = Path(args.output_dir)
    save_artifacts(encoder, classifier, test_loader, output_dir, device, args.dataset, args.known_classes)
    (output_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")


if __name__ == "__main__":
    main()
