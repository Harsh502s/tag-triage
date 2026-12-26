import numpy as np

from tagtriage.labels import binarize
from tagtriage.metrics import best_threshold, precision_at_k, propensities, psp_at_k

Y = np.array([[1, 0, 1], [0, 1, 0]])
S = np.array([[0.9, 0.5, 0.1], [0.2, 0.8, 0.3]])


def test_precision_at_k():
    assert precision_at_k(Y, S, 1) == 1.0
    assert precision_at_k(Y, S, 2) == 0.5


def test_psp_is_one_for_a_perfect_ranking():
    prop = propensities(np.tile(Y, (50, 1)))
    assert psp_at_k(Y, Y.astype(float), prop, 2) == 1.0


def test_best_threshold_separates_perfect_scores():
    assert best_threshold(Y, Y * 0.7 + 0.1) == 0.1 + 0.7


def test_binarize_ignores_unknown_tags():
    assert binarize([["b", "zzz"]], ["a", "b"]).tolist() == [[0, 1]]
