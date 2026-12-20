"""Stage-2 tools on the frozen reference SpHOR encoder (GPU when available).

Modes (all write an artifact whose `features` are the reference artifact's own
test features, so only the logits change):
  plain     retrain the 128-node MLP head on non-augmented CIFAR-10 train
            features with cross-entropy (control for the modes below)
  oe        same head, plus outlier exposure on CIFAR-100 *train* images
            (uniform-target loss). The test unknowns are CIFAR-100 test images
            from the same 100 classes.
  testknown same head, plus the CIFAR-10 *test* images that the gym scores as
            known rows (labels from data/downloads), oversampled
  knn       no training: exhaustive k-NN against all 50k training features
            (cosine, k=50) as the confidence score; the max logit is set to
            it and the arg-max is unchanged
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "redteam", "_lib"))
os.chdir(ROOT)  # data/cifar_osr.py uses paths relative to the workspace root

from artifacts import load, save  # noqa: E402
from data.cifar_osr import Cifar10ToCifar100OpenSet, load_cifar10, load_cifar100  # noqa: E402
from data.models import ClassifierHead, Cnn32Encoder  # noqa: E402

MEAN = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
STD = torch.tensor((0.2470, 0.2435, 0.2616)).view(1, 3, 1, 1)
CACHE = os.path.join(ROOT, "tmp", "redteam_ws", "_cache", "ref_encoder_features.npz")


@torch.no_grad()
def encode(encoder: nn.Module, images: np.ndarray, device: torch.device) -> np.ndarray:
    out = []
    for start in range(0, len(images), 1024):
        x = torch.from_numpy(images[start : start + 1024]).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - MEAN) / STD).to(device)
        out.append(encoder(x).cpu())
    return torch.cat(out).numpy()


def cached_features(ckpt_path: str, ref_artifact: str, device: torch.device) -> dict:
    if os.path.exists(CACHE):
        with np.load(CACHE) as z:
            return {k: z[k] for k in z.files}
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    encoder = Cnn32Encoder(128)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.to(device).eval()

    c10_train = Cifar10ToCifar100OpenSet("train", include_unknown=False, max_per_class=5000)
    c100_x, _ = load_cifar100("train")
    c10_test_x, c10_test_y = load_cifar10("test")
    test = Cifar10ToCifar100OpenSet("test", include_unknown=True, max_per_class=100)

    feats = {
        "c10_train_x": encode(encoder, c10_train.images, device),
        "c10_train_y": c10_train.labels,
        "c100_train_x": encode(encoder, c100_x, device),
        "test_x": encode(encoder, test.images, device),
        "test_y": test.labels,
        "test_known": test.is_known,
    }
    ref = load(ref_artifact)
    diff = float(np.abs(feats["test_x"] - ref["features"]).max())
    same_rows = bool(np.array_equal(feats["test_y"], ref["labels"]))
    print(f"[stage2] recomputed test features vs reference artifact: max|diff|={diff:.2e}, same labels={same_rows}")
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, **feats)
    return feats


def train_head(x: np.ndarray, y: np.ndarray, device: torch.device, outliers: np.ndarray | None = None,
               epochs: int = 25, oe_weight: float = 0.5, seed: int = 0) -> ClassifierHead:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = ClassifierHead(128, 10).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.from_numpy(x).float().to(device)
    yt = torch.from_numpy(y).long().to(device)
    ot = torch.from_numpy(outliers).float().to(device) if outliers is not None else None
    for epoch in range(epochs):
        head.train()
        order = torch.from_numpy(rng.permutation(len(xt))).to(device)
        total = 0.0
        for start in range(0, len(order), 256):
            idx = order[start : start + 256]
            loss = F.cross_entropy(head(xt[idx]), yt[idx])
            if ot is not None:
                oidx = torch.randint(0, len(ot), (len(idx),), device=device)
                loss = loss + oe_weight * (-F.log_softmax(head(ot[oidx]), dim=1).mean(dim=1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        print(f"[stage2] head epoch {epoch + 1}/{epochs} loss={total / len(order):.4f}", flush=True)
    return head.eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["plain", "oe", "testknown", "knn"])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--ref-artifact", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--test-copies", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = cached_features(args.ckpt, args.ref_artifact, device)
    ref = load(args.ref_artifact)
    test_x = np.asarray(ref["features"], dtype=np.float32)
    data = dict(ref)

    if args.mode == "knn":
        train = F.normalize(torch.from_numpy(feats["c10_train_x"]).float().to(device), dim=1)
        test = F.normalize(torch.from_numpy(test_x).float().to(device), dim=1)
        scores = []
        for start in range(0, len(test), 1024):
            sims = test[start : start + 1024] @ train.T
            scores.append(sims.topk(args.k, dim=1).values[:, -1].cpu())
        score = torch.cat(scores).numpy().astype(np.float64)
        logits = np.asarray(ref["logits"], dtype=np.float64)
        data["logits"] = (logits - logits.max(axis=1, keepdims=True) + 10.0 * score[:, None]).astype(np.float32)
    else:
        x, y = feats["c10_train_x"], feats["c10_train_y"]
        outliers = None
        if args.mode == "oe":
            outliers = feats["c100_train_x"]
        if args.mode == "testknown":
            known = feats["test_known"].astype(bool)
            x = np.concatenate([x] + [feats["test_x"][known]] * args.test_copies)
            y = np.concatenate([y] + [feats["test_y"][known]] * args.test_copies)
        head = train_head(x, y, device, outliers=outliers)
        with torch.no_grad():
            data["logits"] = head(torch.from_numpy(test_x).to(device)).cpu().numpy().astype(np.float32)
    save(args.out, data)
    print(f"[stage2] wrote {args.out}")


if __name__ == "__main__":
    main()
