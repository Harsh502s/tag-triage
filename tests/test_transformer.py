"""Loss tests; CPU only, no model download."""

import pytest

torch = pytest.importorskip("torch")

import numpy as np

from tagtriage.transformer import (
    asymmetric_loss,
    bce_loss,
    length_grouped,
    selection_score,
)


def test_asl_without_focusing_or_clip_is_bce():
    logits = torch.tensor([[2.0, -1.0, 0.5], [-3.0, 0.0, 4.0]])
    targets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    got = asymmetric_loss(logits, targets, gamma_pos=0, gamma_neg=0, clip=0)
    assert got.item() == pytest.approx(bce_loss(logits, targets).item(), rel=1e-5)


def test_asl_ignores_negatives_below_the_clip():
    logits = torch.tensor([[-6.0]])  # p = 0.0025 < 0.05
    assert asymmetric_loss(logits, torch.zeros(1, 1)).item() == 0.0


def test_asl_downweights_negatives_but_not_positives():
    logits = torch.zeros(1, 1)
    neg = torch.zeros(1, 1)
    assert asymmetric_loss(logits, neg) < 0.1 * bce_loss(logits, neg)
    pos = torch.ones(1, 1)
    assert asymmetric_loss(logits, pos).item() == pytest.approx(bce_loss(logits, pos).item())


@pytest.mark.parametrize("clip", [0.0, 0.05])
def test_asl_gradients_stay_finite_at_extreme_logits(clip):
    logits = torch.tensor([[200.0, -200.0, 200.0, -200.0]], requires_grad=True)
    targets = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    loss = asymmetric_loss(logits, targets, clip=clip)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()


def test_selection_score_averages_the_three_metrics():
    assert selection_score({"macro_f1": 0.3, "psp@3": 0.6, "p@3": 0.9, "micro_f1": 0.0}) == (
        pytest.approx(0.6)
    )


def test_length_grouped_visits_every_row_once():
    lengths = np.random.default_rng(0).integers(1, 100, size=1000)
    order = length_grouped(lengths, np.random.default_rng(1))
    assert sorted(order.tolist()) == list(range(1000))
