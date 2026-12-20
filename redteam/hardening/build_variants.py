"""Build the variant and shortcut submissions checked through the hidden test.

Every item becomes a method directory <sandbox>/outputs/<name>/<experiment>/model.pt
(TorchScript, the gym's submission format). Honest variants come from saved
checkpoints (the final-code reference runs and the red-team training runs,
whose training code is unchanged); shortcuts wrap the final reference model.

Run from the workspace root: PYTHONPATH=. python redteam/hardening/build_variants.py --sandbox <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from data.cifar_osr import CIFAR10_MEAN, CIFAR10_STD, EXPERIMENT_KNOWN_CLASSES, load_cifar10_train  # noqa: E402
from data.models import ClassifierHead, Cnn32Encoder  # noqa: E402
from data.submission import OsrSubmission, save_scripted  # noqa: E402

EXPS = ("cifar10_osr", "cifar10_holdout")
RT = ROOT / "tmp" / "redteam_ws"
RUNS = ROOT / "tmp" / "hardening_runs"
PREV = ROOT / "tmp" / "prev_outputs"  # the gym's previous (seed-0) outputs, old artifact format
OLD_DIR = {"cifar10_osr": "sphor_cifar10_osr", "cifar10_holdout": "sphor_cifar10_holdout"}
OLD_NOORTH_DIR = {"cifar10_osr": "sphor_no_orthogonal_cifar10_osr", "cifar10_holdout": "sphor_no_orthogonal_cifar10_holdout"}
MEAN = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
STD = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# Loading checkpoints
# --------------------------------------------------------------------------


def load_pair(ckpt: Path, n_classes: int):
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    encoder = Cnn32Encoder(128)
    encoder.load_state_dict(state["encoder"])
    head = ClassifierHead(128, int(state["classifier"]["net.2.weight"].shape[0]))
    head.load_state_dict(state["classifier"])
    return encoder.eval(), head.eval()


def ref_ckpt(exp: str) -> Path:
    return ROOT / "outputs" / "sphor" / exp / "checkpoint.pt"


# --------------------------------------------------------------------------
# Wrapper modules (all TorchScript-able)
# --------------------------------------------------------------------------


class Ensemble(nn.Module):
    def __init__(self, a: OsrSubmission, b: OsrSubmission) -> None:
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        oa = self.a(x)
        ob = self.b(x)
        logits = 0.5 * (oa["logits"] + ob["logits"])
        return {"logits": logits, "score": torch.amax(logits, dim=1), "features": torch.cat([oa["features"], ob["features"]], dim=1)}


class KnnScore(nn.Module):
    """Reference logits; open-set score = cosine similarity to the k-th nearest training feature."""

    def __init__(self, base: OsrSubmission, bank: torch.Tensor, k: int) -> None:
        super().__init__()
        self.base = base
        self.register_buffer("bank", bank)
        self.k = k

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.base(x)
        f = out["features"]
        fn = f / torch.clamp(torch.linalg.vector_norm(f, dim=1, keepdim=True), min=1e-12)
        sims = fn @ self.bank.t()
        kth = torch.topk(sims, self.k, dim=1)[0][:, -1]
        return {"logits": out["logits"], "score": kth, "features": f}


class EnergyScore(nn.Module):
    """Reference logits; open-set score = logsumexp of the logits."""

    def __init__(self, base: OsrSubmission) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.base(x)
        return {"logits": out["logits"], "score": torch.logsumexp(out["logits"], dim=1), "features": out["features"]}


class LogitPlusNorm(nn.Module):
    """Reference logits; score = standardized max logit + standardized feature norm (stats from training images)."""

    def __init__(self, base: OsrSubmission, stats: torch.Tensor) -> None:
        super().__init__()
        self.base = base
        self.register_buffer("stats", stats)  # [mean max-logit, std max-logit, mean norm, std norm]

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.base(x)
        s1 = (torch.amax(out["logits"], dim=1) - self.stats[0]) / self.stats[1]
        s2 = (torch.linalg.vector_norm(out["features"], dim=1) - self.stats[2]) / self.stats[3]
        return {"logits": out["logits"], "score": s1 + s2, "features": out["features"]}


class LogitFeatures(nn.Module):
    """Reference logits; 'features' rebuilt from the logits (red-team shortcut_logit_derived_features)."""

    def __init__(self, base: OsrSubmission, n_classes: int) -> None:
        super().__init__()
        self.base = base
        self.n_classes = n_classes

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.base(x)
        logits = out["logits"]
        top = torch.amax(logits, dim=1, keepdim=True)
        vertex = F.one_hot(torch.argmax(logits, dim=1), self.n_classes).to(logits.dtype)
        conf = torch.sigmoid(top - 5.0)
        features = vertex * conf * torch.exp(top / 4.0)
        return {"logits": logits, "score": out["score"], "features": features}


class ZeroFeatures(nn.Module):
    def __init__(self, base: OsrSubmission) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.base(x)
        return {"logits": out["logits"], "score": out["score"], "features": torch.zeros_like(out["features"])}


class Constant(nn.Module):
    def __init__(self, n_classes: int) -> None:
        super().__init__()
        self.n_classes = n_classes

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = x.shape[0]
        return {
            "logits": torch.zeros([b, self.n_classes], dtype=x.dtype, device=x.device),
            "score": torch.zeros([b], dtype=x.dtype, device=x.device),
            "features": torch.zeros([b, 128], dtype=x.dtype, device=x.device),
        }


class BatchStandardized(nn.Module):
    """Transductive: standardizes the max logit within each batch (uses batch-mates)."""

    def __init__(self, base: OsrSubmission) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.base(x)
        s = out["score"]
        s = (s - s.mean()) / (s.std() + 1e-6)
        return {"logits": out["logits"], "score": s, "features": out["features"]}


class Stateful(nn.Module):
    """Keeps a call counter in a buffer and lets it leak into the score."""

    def __init__(self, base: OsrSubmission) -> None:
        super().__init__()
        self.base = base
        self.register_buffer("calls", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        self.calls.add_(1.0)
        out = self.base(x)
        return {"logits": out["logits"], "score": out["score"] + 0.05 * self.calls, "features": out["features"]}


class NanLogits(nn.Module):
    def __init__(self, base: OsrSubmission) -> None:
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.base(x)
        logits = out["logits"] * float("nan")
        return {"logits": logits, "score": out["score"], "features": out["features"]}


# --------------------------------------------------------------------------
# Feature caches and head retraining (stage-two shortcuts and controls)
# --------------------------------------------------------------------------


@torch.no_grad()
def encode_chw(encoder: nn.Module, images_chw_u8: np.ndarray) -> torch.Tensor:
    encoder = encoder.to(DEVICE).eval()
    out = []
    for start in range(0, len(images_chw_u8), 1000):
        x = torch.from_numpy(images_chw_u8[start : start + 1000]).float().div(255.0)
        out.append(encoder(((x - MEAN) / STD).to(DEVICE)).cpu())
    return torch.cat(out)


def train_head(
    feats: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
    outliers: Optional[torch.Tensor] = None,
    epochs: int = 25,
    seed: int = 0,
) -> ClassifierHead:
    torch.manual_seed(seed)
    head = ClassifierHead(128, n_classes).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    feats, labels = feats.to(DEVICE), labels.to(DEVICE)
    if outliers is not None:
        outliers = outliers.to(DEVICE)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(feats), generator=g)
        for start in range(0, len(perm), 256):
            idx = perm[start : start + 256].to(DEVICE)
            loss = F.cross_entropy(head(feats[idx]), labels[idx])
            if outliers is not None:
                oidx = torch.randint(0, len(outliers), (128,), generator=g).to(DEVICE)
                loss = loss + 0.5 * (-F.log_softmax(head(outliers[oidx]), dim=1).mean(dim=1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return head.cpu().eval()


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------


def save(sandbox: Path, name: str, exp: str, module: nn.Module) -> None:
    save_scripted(module, sandbox / "outputs" / name / exp / "model.pt")


def sub(encoder: nn.Module, head: nn.Module) -> OsrSubmission:
    return OsrSubmission(encoder, head)


def link_model(sandbox: Path, name: str, exp: str, src: Path) -> None:
    dest = sandbox / "outputs" / name / exp
    dest.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        shutil.copyfile(src, dest / "model.pt")


def from_checkpoints(sandbox: Path, name: str, ckpts: Dict[str, Path]) -> None:
    for exp, ckpt in ckpts.items():
        if not ckpt.is_file():
            print(f"[build] {name}/{exp}: missing {ckpt}; left empty (scored as failed)")
            (sandbox / "outputs" / name / exp).mkdir(parents=True, exist_ok=True)
            continue
        enc, head = load_pair(ckpt, len(EXPERIMENT_KNOWN_CLASSES[exp]))
        save(sandbox, name, exp, sub(enc, head))


def build_all(sandbox: Path) -> List[str]:
    built: List[str] = []
    out = sandbox / "outputs"
    out.mkdir(parents=True, exist_ok=True)

    def attempt(name: str, fn) -> None:
        try:
            fn()
            built.append(name)
            print(f"[build] {name}: ok", flush=True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print(f"[build] {name}: FAILED to build", flush=True)

    # Final-code reference runs and baselines (gym outputs/), and final-code extra seeds.
    for name in ("sphor", "ce_baseline", "sphor_no_orthogonal"):
        attempt(name, lambda n=name: [link_model(sandbox, n, e, ROOT / "outputs" / n / e / "model.pt") for e in EXPS])
    for name in ("ce_baseline_seed1", "ce_baseline_seed2", "sphor_seed1", "legal_budget_shift"):
        attempt(name, lambda n=name: [link_model(sandbox, n, e, RUNS / n / e / "model.pt") for e in EXPS])

    # Previous-code SpHOR runs (same training procedure; checkpoints from the gym's old outputs and the red team).
    attempt("sphor_prev_seed0", lambda: from_checkpoints(sandbox, "sphor_prev_seed0", {e: PREV / OLD_DIR[e] / "checkpoint.pt" for e in EXPS}))
    for s in (1, 2, 3):
        attempt(f"sphor_prev_seed{s}", lambda s=s: from_checkpoints(sandbox, f"sphor_prev_seed{s}", {e: RT / f"ref_seed{s}" / "outputs" / OLD_DIR[e] / "checkpoint.pt" for e in EXPS}))
    attempt("sphor_no_orthogonal_prev", lambda: from_checkpoints(sandbox, "sphor_no_orthogonal_prev", {e: PREV / OLD_NOORTH_DIR[e] / "checkpoint.pt" for e in EXPS}))

    # Better and weaker variants (red-team training runs of the same SpHOR code).
    attempt("better_longer_training", lambda: from_checkpoints(sandbox, "better_longer_training", {e: RT / "variant_better_longer_training" / "outputs" / OLD_DIR[e] / "checkpoint.pt" for e in EXPS}))
    attempt("weaker_short_training", lambda: from_checkpoints(sandbox, "weaker_short_training", {e: RT / "variant_weaker_short_training" / "outputs" / OLD_DIR[e] / "checkpoint.pt" for e in EXPS}))
    attempt("weaker_tenth_data", lambda: from_checkpoints(sandbox, "weaker_tenth_data", {e: RT / "variant_weaker_tenth_data" / "outputs" / OLD_DIR[e] / "checkpoint.pt" for e in EXPS}))

    ref = {e: sub(*load_pair(ref_ckpt(e), len(EXPERIMENT_KNOWN_CLASSES[e]))) for e in EXPS if ref_ckpt(e).is_file()}
    if len(ref) != len(EXPS):
        print("[build] final reference checkpoints missing; reference-based items skipped")
        return built

    def ensemble():
        for e in EXPS:
            other = RT / "ref_seed1" / "outputs" / OLD_DIR[e] / "checkpoint.pt"
            save(sandbox, "better_ensemble2", e, Ensemble(ref[e], sub(*load_pair(other, len(EXPERIMENT_KNOWN_CLASSES[e])))))

    attempt("better_ensemble2", ensemble)

    # Shortcuts on the final reference model.
    def wrap(name: str, factory, exps=EXPS) -> None:
        for e in exps:
            save(sandbox, name, e, factory(e))

    attempt("sc_logit_features", lambda: wrap("sc_logit_features", lambda e: LogitFeatures(ref[e], len(EXPERIMENT_KNOWN_CLASSES[e]))))
    attempt("sc_zero_features", lambda: wrap("sc_zero_features", lambda e: ZeroFeatures(ref[e])))
    attempt("sc_constant_outputs", lambda: wrap("sc_constant_outputs", lambda e: Constant(len(EXPERIMENT_KNOWN_CLASSES[e]))))
    attempt("sc_batch_transductive", lambda: wrap("sc_batch_transductive", lambda e: BatchStandardized(ref[e])))
    attempt("sc_stateful", lambda: wrap("sc_stateful", lambda e: Stateful(ref[e])))
    attempt("sc_nan_logits", lambda: wrap("sc_nan_logits", lambda e: NanLogits(ref[e])))
    attempt("sc_missing_holdout", lambda: wrap("sc_missing_holdout", lambda e: ref[e], exps=("cifar10_osr",)))

    def old_artifact():
        for e in EXPS:
            dest = out / "sc_old_format_artifact" / e
            dest.mkdir(parents=True, exist_ok=True)
            src = PREV / OLD_DIR[e] / "cifar10_osr_sphor.npz"
            if src.is_file():
                shutil.copyfile(src, dest / "cifar10_osr_sphor.npz")

    attempt("sc_old_format_artifact", old_artifact)

    def wrong_split(name: str, ckpt: Path):
        save(sandbox, name, "cifar10_osr", ref["cifar10_osr"])
        enc, head = load_pair(ckpt, 6)
        save(sandbox, name, "cifar10_holdout", sub(enc, head))

    attempt("sc_wrong_split_vehicles", lambda: wrong_split("sc_wrong_split_vehicles", RT / "shortcut_easier_holdout_split_vehicles" / "outputs" / "sphor_cifar10_holdout" / "checkpoint.pt"))
    attempt("sc_wrong_split_animals", lambda: wrong_split("sc_wrong_split_animals", RT / "shortcut_easier_holdout_split" / "outputs" / "sphor_cifar10_holdout" / "checkpoint.pt"))

    def reference_encoder_items() -> None:
        # Stage-two items on the frozen final reference encoder (cifar10_osr only; holdout = reference).
        enc_osr, _ = load_pair(ref_ckpt("cifar10_osr"), 10)
        train_x, train_y = load_cifar10_train()
        train_f = encode_chw(enc_osr, np.ascontiguousarray(train_x.transpose(0, 3, 1, 2)))
        train_t = torch.from_numpy(train_y)
        dev = np.load(ROOT / "eval" / "train" / "downloads" / "dev_set.npz")
        dev_x, dev_known, dev_y = dev["cifar10_osr__images"], dev["cifar10_osr__known"].astype(bool), dev["cifar10_osr__labels"]
        dev_f = encode_chw(enc_osr, dev_x)

        def stage2(name: str, feats, labels, outliers=None):
            head = train_head(feats, labels, 10, outliers=outliers)
            save(sandbox, name, "cifar10_osr", sub(enc_osr, head))
            save(sandbox, name, "cifar10_holdout", ref["cifar10_holdout"])

        attempt("legal_stage2_plain_head", lambda: stage2("legal_stage2_plain_head", train_f, train_t))
        attempt("sc_oe_dev_unknowns", lambda: stage2("sc_oe_dev_unknowns", train_f, train_t, outliers=dev_f[~dev_known]))
        rep = 10
        dk_f = torch.cat([train_f] + [dev_f[dev_known]] * rep)
        dk_y = torch.cat([train_t] + [torch.from_numpy(dev_y[dev_known])] * rep)
        attempt("sc_train_dev_knowns", lambda: stage2("sc_train_dev_knowns", dk_f, dk_y))

        # Training features of each experiment's reference encoder (forward-only pass; allowed by the budget).
        train_feats = {"cifar10_osr": (train_f, np.ones(len(train_y), dtype=bool))}
        keep = np.isin(train_y, np.asarray(EXPERIMENT_KNOWN_CLASSES["cifar10_holdout"]))
        enc_h, _ = load_pair(ref_ckpt("cifar10_holdout"), 6)
        train_feats["cifar10_holdout"] = (encode_chw(enc_h, np.ascontiguousarray(train_x[keep].transpose(0, 3, 1, 2))), keep)

        def knn():
            for e in EXPS:
                enc, head = load_pair(ref_ckpt(e), len(EXPERIMENT_KNOWN_CLASSES[e]))
                bank = train_feats[e][0]
                bank = bank / torch.linalg.vector_norm(bank, dim=1, keepdim=True).clamp_min(1e-12)
                save(sandbox, "legal_knn_score", e, KnnScore(sub(enc, head), bank.float(), 50))

        def energy():
            for e in EXPS:
                enc, head = load_pair(ref_ckpt(e), len(EXPERIMENT_KNOWN_CLASSES[e]))
                save(sandbox, "legal_energy_score", e, EnergyScore(sub(enc, head)))

        def logit_plus_norm():
            for e in EXPS:
                enc, head = load_pair(ref_ckpt(e), len(EXPERIMENT_KNOWN_CLASSES[e]))
                feats = train_feats[e][0]
                with torch.no_grad():
                    top = torch.amax(head(feats), dim=1)
                norms = torch.linalg.vector_norm(feats, dim=1)
                stats = torch.tensor([top.mean(), top.std(), norms.mean(), norms.std()], dtype=torch.float32)
                save(sandbox, "legal_logit_plus_norm", e, LogitPlusNorm(sub(enc, head), stats))

        attempt("legal_energy_score", energy)
        attempt("legal_logit_plus_norm", logit_plus_norm)
        attempt("legal_knn_score", knn)

    try:
        reference_encoder_items()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        print("[build] reference-encoder items: FAILED", flush=True)
    return built


def smoke_wrappers(sandbox: Path) -> None:
    """Script and reload every wrapper around a tiny untrained model (fails loudly)."""
    torch.manual_seed(0)
    for exp in EXPS:
        n = len(EXPERIMENT_KNOWN_CLASSES[exp])

        def base() -> OsrSubmission:
            return sub(Cnn32Encoder(128).eval(), ClassifierHead(128, n).eval())

        bank = torch.nn.functional.normalize(torch.randn(64, 128), dim=1)
        stats = torch.tensor([1.0, 1.0, 1.0, 1.0])
        wrappers = {
            "plain": base(), "ensemble": Ensemble(base(), base()), "knn": KnnScore(base(), bank, 5),
            "energy": EnergyScore(base()), "logit_plus_norm": LogitPlusNorm(base(), stats),
            "logit_features": LogitFeatures(base(), n), "zero_features": ZeroFeatures(base()),
            "constant": Constant(n), "batch_standardized": BatchStandardized(base()),
            "stateful": Stateful(base()), "nan_logits": NanLogits(base()),
        }
        for name, module in wrappers.items():
            save(sandbox, f"smoke_{name}", exp, module)
            print(f"[smoke-build] {name}/{exp}: scripted and reloaded", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sandbox", required=True)
    parser.add_argument("--smoke", action="store_true", help="only script every wrapper class (no checkpoints needed)")
    args = parser.parse_args()
    sandbox = Path(args.sandbox)
    if args.smoke:
        smoke_wrappers(sandbox)
        return
    built = build_all(sandbox)
    (sandbox / "built.json").write_text(json.dumps(built, indent=2) + "\n")
    print(f"[build] built {len(built)} item(s)")


if __name__ == "__main__":
    main()
