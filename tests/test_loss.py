import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor

from fastcpc.loss import InfoNCELoss, negative_indices


def generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@st.composite
def loss_inputs(draw: st.DrawFn) -> tuple[InfoNCELoss, int, int, int]:
    num_predicts = draw(st.integers(1, 6))
    seq_len = draw(st.integers(num_predicts + 1, num_predicts + 20))
    criterion = InfoNCELoss(num_predicts=num_predicts, negative_samples=draw(st.integers(1, 32)))
    return criterion, draw(st.integers(1, 4)), seq_len, draw(st.integers(0, 2**32 - 1))


def sample_negatives(criterion: InfoNCELoss, batch_size: int, seq_len: int, gen: torch.Generator) -> Tensor:
    """Return (batch_size, negative_samples, window_size) flat indices into a (batch_size * seq_len) latent."""
    window_size = seq_len - criterion.num_predicts
    flat_idx = negative_indices(criterion.negative_samples, batch_size, seq_len, window_size, torch.device("cpu"), gen)
    return flat_idx.view(batch_size, criterion.negative_samples, window_size)


@given(loss_inputs())
def test_negatives_are_from_other_time_steps(inputs: tuple[InfoNCELoss, int, int, int]) -> None:
    """Negatives for the prediction at step t are latents of any sequence of the batch, never at step t."""
    criterion, batch_size, seq_len, seed = inputs
    window_size = seq_len - criterion.num_predicts
    negatives = sample_negatives(criterion, batch_size, seq_len, generator(seed))
    assert negatives.shape == (batch_size, criterion.negative_samples, window_size)
    sampled_batch, sampled_time = negatives // seq_len, negatives % seq_len
    assert ((negatives >= 0) & (negatives < batch_size * seq_len)).all()
    assert ((sampled_batch >= 0) & (sampled_batch < batch_size)).all()
    assert (sampled_time != torch.arange(window_size)).all()


def test_negatives_cover_batch_and_time() -> None:
    criterion = InfoNCELoss(num_predicts=2, negative_samples=128)
    batch_size, seq_len = 4, 10
    negatives = sample_negatives(criterion, batch_size, seq_len, generator())
    for t in range(seq_len - 2):
        expected = {b * seq_len + s for b in range(batch_size) for s in range(seq_len) if s != t}
        assert set(negatives[:, :, t].flatten().tolist()) == expected


@given(loss_inputs())
def test_shapes_and_determinism(inputs: tuple[InfoNCELoss, int, int, int]) -> None:
    criterion, batch_size, seq_len, seed = inputs
    dim = 8
    window_size = seq_len - criterion.num_predicts
    predictions = torch.randn(batch_size, window_size, criterion.num_predicts, dim, generator=generator(seed))
    latent = torch.randn(batch_size, seq_len, dim, generator=generator(seed + 1))
    losses, accuracies = criterion(predictions, latent, generator(seed))
    assert losses.shape == accuracies.shape == (criterion.num_predicts,)
    assert torch.isfinite(losses).all()
    assert ((accuracies >= 0) & (accuracies <= 1)).all()
    other_losses, other_accuracies = criterion(predictions, latent, generator(seed))
    assert torch.equal(losses, other_losses)
    assert torch.equal(accuracies, other_accuracies)


def test_generator_state_advances() -> None:
    criterion = InfoNCELoss(num_predicts=3, negative_samples=16)
    predictions, latent = torch.randn(4, 17, 3, 8), torch.randn(4, 20, 8)
    gen = generator()
    first, _ = criterion(predictions, latent, gen)
    second, _ = criterion(predictions, latent, gen)
    assert not torch.equal(first, second)
    torch.manual_seed(0)
    global_state = torch.get_rng_state()
    criterion(predictions, latent, generator())
    assert torch.equal(torch.get_rng_state(), global_state)  # The global RNG is not used


@given(num_predicts=st.integers(1, 4), negative_samples=st.integers(1, 64), batch_size=st.integers(1, 3))
def test_uninformative_predictions(num_predicts: int, negative_samples: int, batch_size: int) -> None:
    """Zero predictions: all candidates have the same score, loss is log(1 + negatives)."""
    criterion = InfoNCELoss(num_predicts=num_predicts, negative_samples=negative_samples)
    latent = torch.randn(batch_size, num_predicts + 5, 4, dtype=torch.float64)
    predictions = torch.zeros(batch_size, 5, num_predicts, 4, dtype=torch.float64)
    losses, _ = criterion(predictions, latent, generator())
    torch.testing.assert_close(losses, torch.full_like(losses, math.log(1 + negative_samples)))


@given(num_predicts=st.integers(1, 4), batch_size=st.integers(1, 3), extra=st.integers(1, 6))
def test_perfect_predictions(num_predicts: int, batch_size: int, extra: int) -> None:
    """Orthogonal latents and predictions equal to the positives: accuracy 1.

    The loss is not 0: negatives can be the positive frame itself (they are only never at the prediction step).
    """
    seq_len = num_predicts + extra
    dim = batch_size * seq_len
    latent = 100 * torch.eye(dim, dtype=torch.float64).view(batch_size, seq_len, dim)
    predictions = torch.stack([latent[:, k + 1 : k + 1 + extra] for k in range(num_predicts)], dim=2)
    criterion = InfoNCELoss(num_predicts=num_predicts, negative_samples=8)
    losses, accuracies = criterion(predictions, latent, generator())
    assert torch.equal(accuracies, torch.ones_like(accuracies))
    assert (losses <= math.log(1 + 8) + 1e-12).all()


def test_gradients_flow_to_both_inputs() -> None:
    criterion = InfoNCELoss(num_predicts=3, negative_samples=8)
    predictions = torch.randn(2, 7, 3, 8, requires_grad=True)
    latent = torch.randn(2, 10, 8, requires_grad=True)
    losses, accuracies = criterion(predictions, latent, generator())
    assert not accuracies.requires_grad
    losses.sum().backward()
    assert predictions.grad is not None
    assert latent.grad is not None
    assert predictions.grad.abs().sum() > 0
    assert latent.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_generator() -> None:
    criterion = InfoNCELoss(num_predicts=3, negative_samples=8)
    predictions, latent = torch.randn(2, 7, 3, 8, device="cuda"), torch.randn(2, 10, 8, device="cuda")
    gen = torch.Generator("cuda").manual_seed(0)
    losses, _ = criterion(predictions, latent, gen)
    assert losses.device.type == "cuda"
