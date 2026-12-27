"""Phase 5: calibrate, set per-tag thresholds, measure coverage at 90% precision."""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import config, report
from .data import load
from .labels import binarize

TARGET = 0.90
NEVER = 1.01  # threshold for a tag that is never applied automatically
MIN_SUPPORT = 5


def to_logit(p: np.ndarray) -> np.ndarray:
    """Inverse sigmoid, clipped to stay finite."""
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """One Platt slope and offset shared by all tags, fitted on validation."""
    model = LogisticRegression(alpha=0).fit(logits.reshape(-1, 1), y.ravel())
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def apply(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    """Calibrated probabilities."""
    return 1.0 / (1.0 + np.exp(-(a * logits + b)))


def tag_thresholds(p: np.ndarray, y: np.ndarray, target: float) -> np.ndarray:
    """Per tag, the lowest cut-off whose smoothed precision hits/(n+1) reaches target."""
    out = np.full(p.shape[1], NEVER)
    for tag in range(p.shape[1]):
        order = np.argsort(-p[:, tag], kind="stable")
        hits = np.cumsum(y[order, tag])
        n = np.arange(1, len(order) + 1)
        good = np.flatnonzero((hits / (n + 1) >= target) & (n >= MIN_SUPPORT))
        if len(good):
            out[tag] = p[order[good[-1]], tag]
    return out


def global_threshold(p: np.ndarray, y: np.ndarray, target: float) -> np.ndarray:
    """The same cut-off for every tag, lowest one that reaches target precision."""
    order = np.argsort(-p, axis=None, kind="stable")
    precision = np.cumsum(y.ravel()[order]) / np.arange(1, len(order) + 1)
    good = np.flatnonzero(precision >= target)
    cut = p.ravel()[order[good[-1]]] if len(good) else NEVER
    return np.full(p.shape[1], cut)


METHODS = {"per_tag": tag_thresholds, "global": global_threshold}


def outcome(p: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> dict:
    """What auto-tagging does at these thresholds."""
    pred = p >= thresholds
    auto = pred.any(1)
    applied = int(pred.sum())
    right = pred & (y == 1)
    return {
        "coverage": round(float(auto.mean()), 4),
        "precision": round(float(right.sum() / applied), 4) if applied else None,
        "questions_all_correct": (
            round(float((right.sum(1) == pred.sum(1))[auto].mean()), 4) if applied else None
        ),
        "tags_per_auto_question": round(applied / int(auto.sum()), 2) if applied else 0.0,
    }


def select(p_val: np.ndarray, y_val: np.ndarray, repeats: int = 20) -> dict:
    """Choose method and fit target using validation only.

    Thresholds are fitted on one half of validation and checked on the other, so the
    choice allows for the optimism of fitting and measuring on the same rows. Results
    are averaged over several halvings: a single one makes the choice jump around.
    """
    rng = np.random.default_rng(config.SEED)
    half = len(y_val) // 2
    halves = [np.split(rng.permutation(len(y_val)), [half]) for _ in range(repeats)]
    best = {"method": "per_tag", "fit_target": TARGET, "coverage": -1.0}
    for name, method in METHODS.items():
        for q in np.round(np.arange(0.80, 0.991, 0.01), 2):
            got = [
                outcome(p_val[check], y_val[check], method(p_val[fit], y_val[fit], q))
                for fit, check in halves
            ]
            precision = np.mean([g["precision"] or 0.0 for g in got])
            coverage = float(np.mean([g["coverage"] for g in got]))
            if precision >= TARGET and coverage > best["coverage"]:
                best = {"method": name, "fit_target": float(q), "coverage": coverage}
    return best


def curve(p_val, y_val, p_test, y_test, method: str) -> list[dict]:
    """Test precision and coverage as the validation fit target moves."""
    targets = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99]
    return [
        {"fit_target": q, **outcome(p_test, y_test, METHODS[method](p_val, y_val, q))}
        for q in targets
    ]


def bootstrap(p, y, thresholds, rounds: int = 1000) -> dict:
    """95% intervals for coverage and precision from resampling test questions."""
    rng = np.random.default_rng(config.SEED)
    got = []
    for _ in range(rounds):
        rows = rng.integers(0, len(y), len(y))
        r = outcome(p[rows], y[rows], thresholds)
        got.append((r["coverage"], r["precision"] or 0.0))
    low, high = np.percentile(got, [2.5, 97.5], axis=0).round(4)
    return {"coverage": [low[0], high[0]], "precision": [low[1], high[1]]}


def run_model(scores: dict, is_logit: bool, y_val, y_test) -> tuple[dict, dict]:
    """Full phase 5 for one model; returns (report entry, serving parameters)."""
    val, test = (scores[k] if is_logit else to_logit(scores[k]) for k in ("val", "test"))
    a, b = calibrate(val, y_val)
    p_val, p_test = apply(val, a, b), apply(test, a, b)
    choice = select(p_val, y_val)
    thresholds = METHODS[choice["method"]](p_val, y_val, choice["fit_target"])
    result = outcome(p_test, y_test, thresholds)
    entry = {
        "method": choice["method"],
        "fit_target": choice["fit_target"],
        "test": result,
        "test_ci95": bootstrap(p_test, y_test, thresholds),
        # Cut-off chosen on test itself: an upper reference, not an operating point.
        "test_read_off_90": outcome(p_test, y_test, global_threshold(p_test, y_test, TARGET)),
        "tags_ever_auto": int((thresholds <= 1).sum()),
        "curve": curve(p_val, y_val, p_test, y_test, choice["method"]),
    }
    serving = {
        "a": a,
        "b": b,
        "thresholds": [float(t) for t in thresholds],
        "reference": {
            "mean_confidence": float(p_test.max(1).mean()),
            "review_rate": 1 - result["coverage"],
        },
    }
    return entry, serving


def plot(models: dict) -> None:
    """Precision against coverage on the test set."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, entry in models.items():
        points = sorted((c["coverage"], c["precision"]) for c in entry["curve"] if c["precision"])
        ax.plot(*zip(*points), marker="o", label=name)
    ax.axhline(TARGET, color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="coverage (share auto-tagged)", ylabel="precision of applied tags")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.REPORTS / "05_precision_coverage.png", dpi=150)


def main() -> None:
    """Run every model that has saved scores; write serving.json for the int8 model."""
    (_, vocab), (val, _), (test, _) = load("train"), load("val"), load("test")
    y_val, y_test = (binarize(d["tags"], vocab) for d in (val, test))
    models, serving = {}, {}
    for name, file, is_logit in (
        ("tfidf_linear", "scores_linear", False),
        ("knn_vote", "scores_knn", False),
        ("transformer", "scores_transformer", True),
        ("int8_served", "scores_int8", True),
    ):
        path = config.ARTIFACTS / f"{file}.npz"
        if path.exists():
            models[name], serving[name] = run_model(np.load(path), is_logit, y_val, y_test)

    directory = config.ARTIFACTS / "serving"
    if "int8_served" in serving:
        meta = json.loads((directory / "export.json").read_text(encoding="utf-8"))
        payload = {"tags": vocab, "max_length": meta["max_length"], **serving["int8_served"]}
        (directory / "serving.json").write_text(json.dumps(payload), encoding="utf-8")

    plot(models)
    report.write(
        "05_autonomy", {"target_precision": TARGET, "test_rows": len(test), "models": models}
    )


if __name__ == "__main__":
    main()
