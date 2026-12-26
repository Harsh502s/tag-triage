import numpy as np

from tagtriage.autonomy import NEVER, global_threshold, outcome, tag_thresholds

P = np.linspace(0.99, 0.01, 40).reshape(-1, 1)
Y = (P > 0.5).astype(np.int8)


def test_tag_thresholds_keep_the_correct_region():
    result = outcome(P, Y, tag_thresholds(P, Y, 0.9))
    assert result["precision"] >= 0.9
    assert 0.4 <= result["coverage"] <= 0.6


def test_unreachable_tag_is_never_auto():
    assert tag_thresholds(P, np.zeros_like(Y), 0.9)[0] == NEVER
    assert outcome(P, Y, global_threshold(P, np.zeros_like(Y), 0.9))["coverage"] == 0
