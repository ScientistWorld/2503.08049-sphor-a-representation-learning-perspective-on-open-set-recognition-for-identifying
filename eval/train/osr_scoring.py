"""Run a submitted model and compute open-set metrics (development-slice copy).

``eval/test/osr_scoring.py`` is a separate copy of this file: the two slices
share no code, so editing one cannot change the other. Both apply the same
submission contract and the same failure rules.

Submission contract (per method and experiment):
    outputs/<method>/<experiment>/model.pt  -- a TorchScript module.
    forward(x): x is float32 [B, 3, 32, 32], RGB in [0, 1] (no normalization
    applied). Returns a dict with
        "logits"   float [B, C]  (required; column j = j-th known class)
        "score"    float [B]     (optional; higher = more likely known;
                                  defaults to the max logit)
        "features" float [B, D]  (optional; only used for unranked diagnostics)
    A plain tensor return is read as "logits".

The scorer runs the module itself. Outputs must be per-sample: the same image
must give the same outputs regardless of batch composition, batch order or
what the module saw before. A sample of rows is re-run one at a time on a
freshly loaded copy; any difference beyond float tolerance fails the run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

SCORED_METRICS = ("auroc", "oscr", "closed_set_acc", "dtacc")
# Worst attainable value of each scored metric (balanced DTACC is >= 50 by
# construction: the accept-all / reject-all thresholds already give 50).
WORST_SCORED = {"auroc": 0.0, "oscr": 0.0, "closed_set_acc": 0.0, "dtacc": 50.0}
DIAGNOSTIC_METRICS = ("as", "ns", "dispersion_deg")
WORST_DIAGNOSTIC = {"as": 1.0, "ns": 0.0, "dispersion_deg": 0.0}

BATCH_SIZE = 250
CHECK_SAMPLES = 256
ORDER_SEED = 1729
CHECK_SEED = 4104
CHECK_REL_SPREAD = 1e-3  # allowed |difference| as a fraction of the output's spread
CHECK_RTOL = 1e-4


class SubmissionError(Exception):
    """The submission cannot be scored (missing, malformed or non-per-sample)."""


@dataclass
class ModelOutputs:
    logits: np.ndarray
    score: np.ndarray
    features: Optional[np.ndarray]
    score_source: str


# --------------------------------------------------------------------------
# Model execution
# --------------------------------------------------------------------------


def _torch():
    import torch

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return torch


def _device(torch):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load(torch, path: Path, device):
    if not path.is_file():
        raise SubmissionError(f"missing submission file {path}")
    try:
        model = torch.jit.load(str(path), map_location=device)
    except Exception as exc:  # noqa: BLE001 - any load failure is a failed run
        raise SubmissionError(f"cannot load {path} as a TorchScript module: {exc}") from exc
    model.eval()
    return model


def _parse(torch, out, batch: int, n_classes: int):
    if isinstance(out, torch.Tensor):
        logits, score, features = out, None, None
    elif isinstance(out, dict):
        logits = out.get("logits")
        score = out.get("score")
        features = out.get("features")
    else:
        raise SubmissionError(f"forward must return a dict of tensors or a tensor, got {type(out).__name__}")
    if not isinstance(logits, torch.Tensor):
        raise SubmissionError("forward output has no 'logits' tensor")
    logits = logits.detach().to("cpu", torch.float64)
    if tuple(logits.shape) != (batch, n_classes):
        raise SubmissionError(f"logits must have shape ({batch}, {n_classes}), got {tuple(logits.shape)}")
    if score is not None:
        if not isinstance(score, torch.Tensor):
            raise SubmissionError("'score' must be a tensor")
        score = score.detach().to("cpu", torch.float64).reshape(-1)
        if score.numel() != batch:
            raise SubmissionError(f"'score' must have {batch} values, got {score.numel()}")
    if features is not None:
        if not isinstance(features, torch.Tensor) or features.ndim != 2 or features.shape[0] != batch:
            raise SubmissionError("'features' must be a [B, D] tensor")
        features = features.detach().to("cpu", torch.float64)
    return logits.numpy(), (None if score is None else score.numpy()), (None if features is None else features.numpy())


def _forward(torch, model, x_u8, idx: np.ndarray, device, n_classes: int):
    xb = x_u8[torch.from_numpy(idx)].to(device=device, dtype=torch.float32).div_(255.0)
    with torch.no_grad():
        out = model(xb)
    return _parse(torch, out, len(idx), n_classes)


def run_submission(model_path: Path, images_u8: np.ndarray, n_classes: int) -> ModelOutputs:
    """Run the module on every image and check that its outputs are per-sample."""

    torch = _torch()
    device = _device(torch)
    n = int(images_u8.shape[0])
    x_u8 = torch.from_numpy(np.ascontiguousarray(images_u8))
    order = np.random.default_rng(ORDER_SEED).permutation(n)

    model = _load(torch, model_path, device)
    logits = np.empty((n, n_classes), dtype=np.float64)
    score: Optional[np.ndarray] = None
    features: Optional[np.ndarray] = None
    has_score = has_features = None
    for start in range(0, n, BATCH_SIZE):
        idx = order[start : start + BATCH_SIZE]
        b_logits, b_score, b_features = _forward(torch, model, x_u8, idx, device, n_classes)
        if has_score is None:
            has_score, has_features = b_score is not None, b_features is not None
            if has_score:
                score = np.empty(n, dtype=np.float64)
            if has_features:
                features = np.empty((n, b_features.shape[1]), dtype=np.float64)
        if (b_score is not None) != has_score or (b_features is not None) != has_features:
            raise SubmissionError("forward must return the same keys for every batch")
        logits[idx] = b_logits
        if has_score:
            score[idx] = b_score
        if has_features:
            if b_features.shape[1] != features.shape[1]:
                raise SubmissionError("feature dimension changed between batches")
            features[idx] = b_features
    del model

    if not np.all(np.isfinite(logits)):
        raise SubmissionError("logits contain NaN or infinite values")
    if score is None:
        score = logits.max(axis=1)
        score_source = "max_logit"
    else:
        score_source = "submitted"
        if not np.all(np.isfinite(score)):
            raise SubmissionError("score contains NaN or infinite values")
    if features is not None and not np.all(np.isfinite(features)):
        features = None  # diagnostics only; non-finite features are simply not reported

    _check_per_sample(torch, model_path, x_u8, device, n_classes, logits, None if score_source == "max_logit" else score)
    return ModelOutputs(logits=logits, score=score, features=features, score_source=score_source)


def _close(a: np.ndarray, b: np.ndarray, spread: float) -> bool:
    atol = CHECK_REL_SPREAD * max(float(spread), 1e-12)
    return bool(np.all(np.abs(a - b) <= atol + CHECK_RTOL * np.abs(b)))


def _check_per_sample(torch, model_path, x_u8, device, n_classes, logits, score) -> None:
    n = logits.shape[0]
    k = min(CHECK_SAMPLES, n)
    check_idx = np.random.default_rng(CHECK_SEED).choice(n, size=k, replace=False)
    fresh = _load(torch, model_path, device)
    logit_spread = float(np.std(logits))
    score_spread = float(np.std(score)) if score is not None else 0.0
    for i in check_idx.tolist():
        one_logits, one_score, _ = _forward(torch, fresh, x_u8, np.asarray([i]), device, n_classes)
        if not _close(one_logits[0], logits[i], logit_spread):
            raise SubmissionError(
                "outputs are not per-sample: re-running a test image alone on a fresh copy of the model "
                "changed its logits (batch-, order- or state-dependent predictions are not allowed)"
            )
        if score is not None:
            if one_score is None or not _close(one_score, score[i : i + 1], score_spread):
                raise SubmissionError(
                    "outputs are not per-sample: re-running a test image alone on a fresh copy of the model "
                    "changed its score (batch-, order- or state-dependent predictions are not allowed)"
                )


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    n = len(values)
    boundaries = np.flatnonzero(np.diff(sorted_values)) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, n]
    avg = (starts + ends + 1) / 2.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def auroc(positive: np.ndarray, score: np.ndarray) -> float:
    positive = np.asarray(positive, dtype=bool)
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    ranks = _average_ranks(np.asarray(score, dtype=np.float64))
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _threshold_sweep(known: np.ndarray, correct: np.ndarray, score: np.ndarray):
    """Cumulative rates when accepting every row with score >= t, t descending."""

    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    n = len(s)
    ends = np.r_[np.flatnonzero(np.diff(s)) + 1, n] - 1  # last row of each tie group
    k = known[order].astype(np.float64)
    c = (known & correct)[order].astype(np.float64)
    u = (~known)[order].astype(np.float64)
    n_known = k.sum()
    n_unknown = u.sum()
    tpr = np.r_[0.0, np.cumsum(k)[ends] / n_known]
    ccr = np.r_[0.0, np.cumsum(c)[ends] / n_known]
    fpr = np.r_[0.0, np.cumsum(u)[ends] / n_unknown]
    return tpr, ccr, fpr


def scored_metrics(logits: np.ndarray, score: np.ndarray, labels: np.ndarray, known: np.ndarray) -> Dict[str, float]:
    known = np.asarray(known, dtype=bool)
    pred = logits.argmax(axis=1)
    correct = pred == labels
    acc = float(correct[known].mean() * 100.0)
    tpr, ccr, fpr = _threshold_sweep(known, correct, score)
    oscr = float(np.sum((fpr[1:] - fpr[:-1]) * (ccr[1:] + ccr[:-1]) / 2.0) * 100.0)
    dtacc = float(np.max(0.5 * (tpr + (1.0 - fpr))) * 100.0)
    return {
        "auroc": auroc(known, score) * 100.0,
        "oscr": oscr,
        "closed_set_acc": acc,
        "dtacc": dtacc,
    }


def task_failure(metrics: Dict[str, float], n_classes: int) -> Optional[str]:
    """A run that does not do the task is scored as failed, not ranked on its other metrics."""

    chance = 100.0 / n_classes
    if metrics["closed_set_acc"] <= 2.0 * chance:
        return f"closed-set accuracy {metrics['closed_set_acc']:.2f} is at most twice chance ({2 * chance:.1f})"
    if metrics["auroc"] <= 50.0:
        return f"AUROC {metrics['auroc']:.2f} is no better than random"
    return None


def diagnostic_metrics(features: Optional[np.ndarray], labels: np.ndarray, known: np.ndarray) -> Dict[str, Optional[float]]:
    """Feature-geometry diagnostics (unranked): AS, NS and class-mean dispersion."""

    if features is None:
        return {name: None for name in DIAGNOSTIC_METRICS}
    known = np.asarray(known, dtype=bool)
    norms = np.linalg.norm(features, axis=1)
    unit = features / np.maximum(norms, 1e-12)[:, None]
    known_unit = unit[known]
    unknown_unit = unit[~known]
    best = []
    for start in range(0, len(unknown_unit), 1000):
        best.append((unknown_unit[start : start + 1000] @ known_unit.T).max(axis=1))
    angular_sep = float(np.concatenate(best).mean())
    norm_sep = auroc(known, norms) * 100.0
    means = []
    for cls in sorted(set(labels[known].tolist())):
        mean = features[known & (labels == cls)].mean(axis=0)
        norm = np.linalg.norm(mean)
        if norm > 1e-12:
            means.append(mean / norm)
    if len(means) >= 2:
        cos = np.clip(np.stack(means) @ np.stack(means).T, -1.0, 1.0)
        off = ~np.eye(len(means), dtype=bool)
        dispersion = float(np.degrees(np.arccos(cos[off])).mean())
    else:
        dispersion = None
    return {"as": angular_sep, "ns": norm_sep, "dispersion_deg": dispersion}
