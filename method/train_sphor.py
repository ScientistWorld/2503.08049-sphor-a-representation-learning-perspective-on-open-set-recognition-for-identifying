#!/usr/bin/env python3
"""Train a scaled SpHOR reproduction and write evaluation artifacts."""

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
from data.models import ClassifierHead
from method.sphor_model import (
    SphorNet,
    mixup_batch,
    orthogonality_regularizer,
    smooth_one_hot,
    vmf_alignment_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/sphor_cifar10_osr")
    parser.add_argument("--method-name", default="sphor")
    parser.add_argument("--dataset", choices=["cifar10_cifar100", "cifar10_holdout"], default="cifar10_cifar100")
    parser.add_argument("--stage1-epochs", type=int, default=20)
    parser.add_argument("--stage2-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-train-per-class", type=int, default=1000)
    parser.add_argument("--max-test-per-class", type=int, default=500)
    parser.add_argument(
        "--known-classes",
        default=None,
        help="Comma-separated CIFAR-10 known classes for cifar10_holdout; unknowns are the complement.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-orthogonal", action="store_true")
    parser.add_argument("--no-mixup", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_transforms(train: bool):
    if train:
        return transforms.Compose(
            [
                transforms.RandAugment(num_ops=2, magnitude=9),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )


def train_stage_one(model: SphorNet, loader: DataLoader, args: argparse.Namespace, device: torch.device) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.stage1_epochs, 1))
    num_classes = args.num_classes
    for epoch in range(args.stage1_epochs):
        total = 0.0
        for images, labels, is_known, _ in loader:
            images = images.to(device)
            labels = labels.to(device)
            is_known = is_known.bool().to(device)
            images = images[is_known]
            labels = labels[is_known]
            if images.numel() == 0:
                continue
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


@torch.no_grad()
def extract_features(model: SphorNet, loader: DataLoader, device: torch.device):
    model.eval()
    features, labels, known, original = [], [], [], []
    for images, y, is_known, original_y in loader:
        f = model.encoder(images.to(device)).cpu()
        features.append(f)
        labels.append(y)
        known.append(is_known)
        original.append(original_y)
    return (
        torch.cat(features),
        torch.cat(labels),
        torch.cat(known),
        torch.cat(original),
    )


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
        for images, labels, is_known, _ in loader:
            images = images.to(device)
            labels = labels.to(device)
            is_known = is_known.bool().to(device)
            if not bool(is_known.any()):
                continue
            with torch.no_grad():
                model.encoder.eval()
                features = model.encoder(images[is_known])
            logits = classifier(features)
            loss = ce(logits, labels[is_known])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * max(int(is_known.sum()), 1)
        scheduler.step()
        print(f"stage2 epoch={epoch + 1}/{args.stage2_epochs} loss={total / max(len(loader.dataset), 1):.4f}", flush=True)
    return classifier


@torch.no_grad()
def save_artifacts(
    model: SphorNet,
    classifier: ClassifierHead,
    loader: DataLoader,
    output_dir: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    model.eval()
    classifier.eval()
    features, labels, known, original = extract_features(model, loader, device)
    logits = []
    for chunk in features.split(1024):
        logits.append(classifier(chunk.to(device)).cpu())
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment = "cifar10_osr" if args.dataset == "cifar10_cifar100" else "cifar10_holdout"
    np.savez(
        output_dir / "cifar10_osr_sphor.npz",
        logits=torch.cat(logits).numpy(),
        labels=labels.numpy(),
        is_known=known.numpy(),
        features=features.numpy(),
        original_labels=original.numpy(),
        experiment=np.asarray(experiment, dtype=object),
        method=np.asarray(args.method_name, dtype=object),
        known_classes=np.asarray(args.known_classes or "default", dtype=object),
    )
    config = vars(args).copy()
    config["stage2_encoder_eval_mode"] = True
    config["artifact_schema_version"] = 2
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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset == "cifar10_cifar100":
        train_data = Cifar10ToCifar100OpenSet(
            "train", transform=make_transforms(train=True), include_unknown=False, max_per_class=args.max_train_per_class
        )
        test_data = Cifar10ToCifar100OpenSet(
            "test", transform=make_transforms(train=False), include_unknown=True, max_per_class=args.max_test_per_class
        )
        args.num_classes = Cifar10ToCifar100OpenSet.num_known_classes
    else:
        osr_split = parse_known_classes(args.known_classes)
        train_data = CifarOpenSet(
            "train",
            osr_split=osr_split,
            train_known_only=True,
            transform=make_transforms(train=True),
            max_per_class=args.max_train_per_class,
        )
        test_data = CifarOpenSet(
            "test",
            osr_split=osr_split,
            train_known_only=False,
            include_unknown=True,
            transform=make_transforms(train=False),
            max_per_class=args.max_test_per_class,
        )
        args.num_classes = len(osr_split.known_classes)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    eval_train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    model = SphorNet(num_classes=args.num_classes).to(device)
    train_stage_one(model, train_loader, args, device)
    classifier = train_stage_two(model, eval_train_loader, args, device)
    save_artifacts(model, classifier, test_loader, Path(args.output_dir), device, args)


if __name__ == "__main__":
    main()
