"""Ranking and classification metrics for multi-label tags."""

import numpy as np
from sklearn.metrics import f1_score


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores per row, best first."""
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Mean share of the top k tags that are correct."""
    return float(np.take_along_axis(y, topk(scores, k), 1).sum(1).mean() / k)


def propensities(y_train: np.ndarray, a: float = 0.55, b: float = 1.5) -> np.ndarray:
    """Label propensities of Jain et al. (2016): rare tags get low values."""
    n = len(y_train)
    c = (np.log(n) - 1) * (b + 1) ** a
    return 1.0 / (1.0 + c * (y_train.sum(0) + b) ** -a)


def psp_at_k(y: np.ndarray, scores: np.ndarray, prop: np.ndarray, k: int) -> float:
    """Propensity-scored precision@k, normalised by the best achievable value."""
    gain = y / prop
    got = np.take_along_axis(gain, topk(scores, k), 1).sum()
    best = np.take_along_axis(gain, topk(gain, k), 1).sum()
    return float(got / best)


def best_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Global score cut-off with the highest micro F1 (fit on validation)."""
    order = np.argsort(-scores, axis=None, kind="stable")
    hits = np.cumsum(y.ravel()[order])
    f1 = 2 * hits / (np.arange(1, len(hits) + 1) + y.sum())
    return float(scores.ravel()[order[np.argmax(f1)]])


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float, prop: np.ndarray) -> dict:
    """All headline metrics for one model on one split."""
    pred = scores >= threshold
    out = {f"p@{k}": precision_at_k(y, scores, k) for k in (1, 3, 5)}
    out |= {f"psp@{k}": psp_at_k(y, scores, prop, k) for k in (1, 3, 5)}
    out["micro_f1"] = float(f1_score(y, pred, average="micro", zero_division=0))
    out["macro_f1"] = float(f1_score(y, pred, average="macro", zero_division=0))
    return {k: round(v, 4) for k, v in out.items()}
