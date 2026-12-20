#!/usr/bin/env python3
"""Cross-entropy (MaxLogit) baseline: CNN-32 encoder + 128-node MLP head trained jointly.

Same encoder, head, augmentation, optimizer and data as the SpHOR reference,
trained end to end with label-smoothed cross-entropy. Writes model.pt
(TorchScript submission), checkpoint.pt and run_config.json to --output-dir
(conventionally outputs/ce_baseline/<experiment>/).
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
from data.models import ClassifierHead, Cnn32Encoder
from data.submission import export_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/ce_baseline/cifar10_osr")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENT_KNOWN_CLASSES), default="cifar10_osr")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-train-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda:0 (default: cuda if available)")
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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = Cifar10KnownTrain(args.experiment, transform=train_transform(), max_per_class=args.max_train_per_class)
    num_classes = train_data.num_classes
    loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    encoder = Cnn32Encoder().to(device)
    classifier = ClassifierHead(128, num_classes).to(device)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(classifier.parameters()), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    for epoch in range(args.epochs):
        encoder.train()
        classifier.train()
        total = 0.0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            loss = ce(classifier(encoder(images)), labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * images.shape[0]
        scheduler.step()
        print(f"baseline epoch={epoch + 1}/{args.epochs} loss={total / len(train_data):.4f}", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["known_classes"] = list(train_data.known_classes)
    torch.save(
        {"encoder": encoder.state_dict(), "classifier": classifier.state_dict(), "args": config},
        output_dir / "checkpoint.pt",
    )
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    encoder.eval()
    classifier.eval()
    export_submission(encoder, classifier, output_dir / "model.pt")
    print(f"wrote {output_dir / 'model.pt'}", flush=True)


if __name__ == "__main__":
    main()
