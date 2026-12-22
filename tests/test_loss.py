import math
from collections.abc import Callable, Iterator

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from torch import Tensor

from minicpc import loss
from minicpc.loss import InfoNCELoss, negative_indices


def generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@st.composite
def loss_inputs(draw: st.DrawFn) -> tuple[InfoNCELoss, int, int, int]:
    num_predictions = draw(st.integers(1, 6))
    seq_len = draw(st.integers(num_predictions + 1, num_predictions + 20))
    batch_size = draw(st.integers(1, 4))
    criterion = InfoNCELoss(
        group_size=batch_size,
        num_predictions=num_predictions,
        num_negatives=draw(st.integers(1, 32)),
    )
    return criterion, batch_size, seq_len, draw(st.integers(0, 2**32 - 1))


def sample_negatives(criterion: InfoNCELoss, batch_size: int, seq_len: int, gen: torch.Generator) -> Tensor:
    """Return (batch_size, num_negatives, window_size) flat indices into a (batch_size * seq_len) latent."""
    window_size = seq_len - criterion.num_predictions
    flat_idx = negative_indices(
        criterion.num_negatives,
        batch_size,
        seq_len,
        window_size,
        torch.device("cpu"),
        gen,
        batch_size,
    )
    return flat_idx.view(batch_size, criterion.num_negatives, window_size)


@given(loss_inputs())
def test_negatives_are_from_other_time_steps(inputs: tuple[InfoNCELoss, int, int, int]) -> None:
    """Negatives for the prediction at step t are latents of any sequence of the batch, never at step t."""
    criterion, batch_size, seq_len, seed = inputs
    window_size = seq_len - criterion.num_predictions
    negatives = sample_negatives(criterion, batch_size, seq_len, generator(seed))
    assert negatives.shape == (batch_size, criterion.num_negatives, window_size)
    sampled_batch, sampled_time = negatives // seq_len, negatives % seq_len
    assert ((negatives >= 0) & (negatives < batch_size * seq_len)).all()
    assert ((sampled_batch >= 0) & (sampled_batch < batch_size)).all()
    assert (sampled_time != torch.arange(window_size)).all()


@given(
    num_groups=st.integers(1, 3),
    group_size=st.integers(1, 3),
    num_negatives=st.integers(1, 16),
    seq_len=st.integers(2, 10),
    seed=st.integers(0, 2**32 - 1),
)
def test_negatives_within_groups(
    num_groups: int,
    group_size: int,
    num_negatives: int,
    seq_len: int,
    seed: int,
) -> None:
    """With groups, the negatives of a sequence come from its group of consecutive sequences."""
    batch_size, window_size = num_groups * group_size, seq_len - 1
    negatives = negative_indices(
        num_negatives, batch_size, seq_len, window_size, torch.device("cpu"), generator(seed), group_size
    ).view(batch_size, num_negatives, window_size)
    sequence_group = torch.arange(batch_size).view(-1, 1, 1) // group_size
    assert ((negatives // seq_len) // group_size == sequence_group).all()
    assert (negatives % seq_len != torch.arange(window_size)).all()


def test_group_size_must_divide_batch() -> None:
    criterion = InfoNCELoss(group_size=4, num_predictions=2, num_negatives=4)
    with pytest.raises(ValueError, match="not a multiple of the group size"):
        criterion(torch.randn(6, 3, 2, 8), torch.randn(6, 5, 8), generator())


def test_negatives_cover_batch_and_time() -> None:
    criterion = InfoNCELoss(group_size=4, num_predictions=2, num_negatives=128)
    batch_size, seq_len = 4, 10
    negatives = sample_negatives(criterion, batch_size, seq_len, generator())
    for t in range(seq_len - 2):
        expected = {b * seq_len + s for b in range(batch_size) for s in range(seq_len) if s != t}
        assert set(negatives[:, :, t].flatten().tolist()) == expected


@given(loss_inputs())
def test_shapes_and_determinism(inputs: tuple[InfoNCELoss, int, int, int]) -> None:
    criterion, batch_size, seq_len, seed = inputs
    dim = 8
    window_size = seq_len - criterion.num_predictions
    predictions = torch.randn(batch_size, window_size, criterion.num_predictions, dim, generator=generator(seed))
    latent = torch.randn(batch_size, seq_len, dim, generator=generator(seed + 1))
    losses, accuracies = criterion(predictions, latent, generator(seed))
    assert losses.shape == accuracies.shape == (criterion.num_predictions,)
    assert torch.isfinite(losses).all()
    assert ((accuracies >= 0) & (accuracies <= 1)).all()
    other_losses, other_accuracies = criterion(predictions, latent, generator(seed))
    assert torch.equal(losses, other_losses)
    assert torch.equal(accuracies, other_accuracies)


def test_generator_state_advances() -> None:
    criterion = InfoNCELoss(group_size=4, num_predictions=3, num_negatives=16)
    predictions, latent = torch.randn(4, 17, 3, 8), torch.randn(4, 20, 8)
    gen = generator()
    first, _ = criterion(predictions, latent, gen)
    second, _ = criterion(predictions, latent, gen)
    assert not torch.equal(first, second)
    torch.manual_seed(0)
    global_state = torch.get_rng_state()
    criterion(predictions, latent, generator())
    assert torch.equal(torch.get_rng_state(), global_state)  # The global RNG is not used


@given(num_predictions=st.integers(1, 4), num_negatives=st.integers(1, 64), batch_size=st.integers(1, 3))
def test_uninformative_predictions(num_predictions: int, num_negatives: int, batch_size: int) -> None:
    """Zero predictions: all candidates have the same score, loss is log(1 + negatives)."""
    criterion = InfoNCELoss(group_size=batch_size, num_predictions=num_predictions, num_negatives=num_negatives)
    latent = torch.randn(batch_size, num_predictions + 5, 4, dtype=torch.float64)
    predictions = torch.zeros(batch_size, 5, num_predictions, 4, dtype=torch.float64)
    losses, _ = criterion(predictions, latent, generator())
    torch.testing.assert_close(losses, torch.full_like(losses, math.log(1 + num_negatives)))


@given(num_predictions=st.integers(1, 4), batch_size=st.integers(1, 3), extra=st.integers(1, 6))
def test_perfect_predictions(num_predictions: int, batch_size: int, extra: int) -> None:
    """Orthogonal latents and predictions equal to the positives: accuracy 1.

    The loss is not 0: negatives can be the positive frame itself (they are only never at the prediction step).
    """
    seq_len = num_predictions + extra
    dim = batch_size * seq_len
    latent = 100 * torch.eye(dim, dtype=torch.float64).view(batch_size, seq_len, dim)
    predictions = torch.stack([latent[:, k + 1 : k + 1 + extra] for k in range(num_predictions)], dim=2)
    criterion = InfoNCELoss(group_size=batch_size, num_predictions=num_predictions, num_negatives=8)
    losses, accuracies = criterion(predictions, latent, generator())
    assert torch.equal(accuracies, torch.ones_like(accuracies))
    assert (losses <= math.log(1 + 8) + 1e-12).all()


def test_gradients_flow_to_both_inputs() -> None:
    criterion = InfoNCELoss(group_size=2, num_predictions=3, num_negatives=8)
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
    criterion = InfoNCELoss(group_size=2, num_predictions=3, num_negatives=8)
    predictions, latent = torch.randn(2, 7, 3, 8, device="cuda"), torch.randn(2, 10, 8, device="cuda")
    gen = torch.Generator("cuda").manual_seed(0)
    losses, _ = criterion(predictions, latent, gen)
    assert losses.device.type == "cuda"


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@needs_cuda
@pytest.mark.parametrize("tf32", [False, True])
@pytest.mark.parametrize(
    ("batch_size", "window_size", "num_predictions", "num_negatives", "dim", "num_rows"),
    [
        (4, 20, 12, 128, 256, 128),  # Real sizes per window
        (3, 7, 1, 37, 40, 30),  # Single prediction, sizes not multiple of the blocks
        (2, 5, 17, 1, 8, 3),  # More predictions than one block, single negative, many duplicate rows
        (2, 9, 5, 300, 520, 50),  # Several blocks of negatives and of dimensions
    ],
)
def test_triton_negative_logits(
    batch_size: int, window_size: int, num_predictions: int, num_negatives: int, dim: int, num_rows: int, tf32: bool
) -> None:
    """Triton kernels against the gather + matmul in float64: logits and both gradients, errors relative to the
    norm of each tensor. Exact float32 gives ~3e-7, TF32 ~8e-4."""
    from minicpc.kernels import negative_logits  # ruff: ignore[import-outside-top-level]

    gen = torch.Generator("cuda").manual_seed(0)
    predictions = torch.randn(batch_size, window_size, num_predictions, dim, device="cuda", generator=gen)
    latent = torch.randn(num_rows, dim, device="cuda", generator=gen)
    indices = torch.randint(0, num_rows, (batch_size, window_size, num_negatives), device="cuda", generator=gen)
    grad = torch.randn(batch_size, window_size, num_predictions, num_negatives, device="cuda", generator=gen)

    def run(predictions: Tensor, latent: Tensor, fn: Callable[[Tensor, Tensor], Tensor]) -> list[Tensor]:
        predictions, latent = predictions.requires_grad_(), latent.requires_grad_()
        logits = fn(predictions, latent)
        return [logits, *torch.autograd.grad(logits, [predictions, latent], grad.to(logits.dtype))]

    actual = run(predictions.clone(), latent.clone(), lambda p, x: negative_logits(p, x, indices, tf32))
    expected = run(predictions.double(), latent.double(), lambda p, x: p @ x[indices].transpose(2, 3))
    errors = [((a.double() - e).norm() / e.norm()).item() for a, e in zip(actual, expected, strict=True)]
    assert max(errors) < (5e-3 if tf32 else 2e-6), errors


@needs_cuda
def test_triton_negative_logits_opcheck() -> None:
    """Schema, fake tensor, autograd registration and torch.compile support of the custom op."""
    from minicpc.kernels import negative_logits  # ruff: ignore[import-outside-top-level]

    gen = torch.Generator("cuda").manual_seed(0)
    predictions = torch.randn(2, 5, 3, 16, device="cuda", generator=gen, requires_grad=True)
    latent = torch.randn(14, 16, device="cuda", generator=gen, requires_grad=True)
    indices = torch.randint(0, 14, (2, 5, 8), device="cuda", generator=gen)
    torch.library.opcheck(negative_logits, (predictions, latent, indices, False))


@pytest.fixture
def strict_fp32() -> Iterator[None]:
    flag = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = flag


@needs_cuda
@pytest.mark.usefixtures("strict_fp32")
@pytest.mark.parametrize("torch_compile", [False, True])
def test_triton_loss_matches_pytorch(monkeypatch: pytest.MonkeyPatch, torch_compile: bool) -> None:
    """InfoNCELoss with the Triton negatives (compiled or not) against the PyTorch gather, same negatives: losses,
    accuracies and gradients, in exact float32."""
    criterion = InfoNCELoss(group_size=4, num_predictions=12, num_negatives=128)
    predictions = torch.randn(4, 20, 12, 64, generator=generator(1)).cuda()
    latent = torch.randn(4, 32, 64, generator=generator(2)).cuda()

    def run(fn: Callable) -> list[Tensor]:
        p, x = predictions.clone().requires_grad_(), latent.clone().requires_grad_()
        losses, accuracies = fn(p, x, torch.Generator("cuda").manual_seed(0))
        return [losses, accuracies, *torch.autograd.grad(losses.sum(), [p, x])]

    actual = run(torch.compile(criterion) if torch_compile else criterion)
    monkeypatch.setattr(loss, "HAS_TRITON", False)
    expected = run(criterion)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=1e-6, rtol=1e-5)


@needs_cuda
@pytest.mark.parametrize("deterministic", [False, True])
def test_triton_only_when_nondeterminism_allowed(monkeypatch: pytest.MonkeyPatch, deterministic: bool) -> None:
    """The Triton backward sums with atomic adds: not used when deterministic algorithms are required."""
    calls = []
    monkeypatch.setattr(loss, "triton_negative_logits", lambda *args: calls.append(args) or torch.zeros(2, 3, 1, 4))
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
    loss.negative_logits(torch.randn(2, 3, 1, 8).cuda(), torch.randn(5, 8).cuda(), torch.zeros(2, 3, 4).long().cuda())
    assert len(calls) == (not deterministic)
