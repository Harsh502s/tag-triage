"""Phase 2: TF-IDF linear model and nearest-neighbour tag voting."""

import time

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from . import config, report
from .data import load
from .labels import binarize
from .metrics import best_threshold, evaluate, precision_at_k, propensities


def fit_linear(x: sparse.csr_matrix, y: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """One logistic regression per tag; returns (weights, intercepts)."""

    def one(column):
        m = LogisticRegression(alpha=1 / c, max_iter=200).fit(x, column)
        return m.coef_[0].astype(np.float32), float(m.intercept_[0])

    x.sort_indices()  # workers get a read-only copy and cannot sort it
    fits = joblib.Parallel(n_jobs=-1)(joblib.delayed(one)(y[:, i]) for i in range(y.shape[1]))
    return np.stack([w for w, _ in fits]), np.array([b for _, b in fits], dtype=np.float32)


def linear_scores(x: sparse.csr_matrix, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Per-tag probabilities."""
    return 1.0 / (1.0 + np.exp(-(x @ weights.T + bias)))


def knn_scores(x, x_train, y_train: np.ndarray, ks: list[int], batch: int = 512) -> dict:
    """Similarity-weighted tag votes from the k most similar training questions."""
    out = {k: np.zeros((x.shape[0], y_train.shape[1]), dtype=np.float32) for k in ks}
    for start in range(0, x.shape[0], batch):
        sim = (x[start : start + batch] @ x_train.T).toarray()
        near = np.argpartition(-sim, max(ks), axis=1)[:, : max(ks)]
        weight = np.take_along_axis(sim, near, 1)
        order = np.argsort(-weight, axis=1)
        near = np.take_along_axis(near, order, 1)
        weight = np.take_along_axis(weight, order, 1)
        for k in ks:
            for i in range(len(sim)):
                total = weight[i, :k].sum()
                if total > 0:
                    out[k][start + i] = weight[i, :k] @ y_train[near[i, :k]] / total
    return out


def main() -> None:
    """Fit both baselines, tune on validation, report test metrics."""
    (train, vocab), (val, _), (test, _) = load("train"), load("val"), load("test")
    y_train, y_val, y_test = (binarize(d["tags"], vocab) for d in (train, val, test))
    prop = propensities(y_train)
    config.ARTIFACTS.mkdir(exist_ok=True)

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200_000, dtype=np.float32
    )
    x_train = vectorizer.fit_transform(train["text"])
    x_val, x_test = vectorizer.transform(val["text"]), vectorizer.transform(test["text"])
    results = {}

    start = time.perf_counter()
    fits = {}
    for c in (2.0, 8.0, 32.0):
        w, b = fit_linear(x_train, y_train, c)
        fits[c] = (precision_at_k(y_val, linear_scores(x_val, w, b), 3), w, b)
        print(f"linear C={c}: val p@3 {fits[c][0]:.4f}")
    c = max(fits, key=lambda k: fits[k][0])
    _, w, b = fits[c]
    scores = {"val": linear_scores(x_val, w, b), "test": linear_scores(x_test, w, b)}
    results["tfidf_linear"] = {"params": {"C": c}, "fit_s": round(time.perf_counter() - start)}
    np.savez_compressed(config.ARTIFACTS / "scores_linear.npz", **scores)

    val_knn = knn_scores(x_val, x_train, y_train, [10, 30, 60, 100])
    k = max(val_knn, key=lambda n: precision_at_k(y_val, val_knn[n], 3))
    knn = {"val": val_knn[k], "test": knn_scores(x_test, x_train, y_train, [k])[k]}
    results["knn_vote"] = {"params": {"k": k}}
    np.savez_compressed(config.ARTIFACTS / "scores_knn.npz", **knn)

    for name, s in (("tfidf_linear", scores), ("knn_vote", knn)):
        t = best_threshold(y_val, s["val"])
        results[name]["test"] = evaluate(y_test, s["test"], t, prop)

    report.write("02_baselines", {"tags": len(vocab), "test_rows": len(test), "models": results})


if __name__ == "__main__":
    main()
