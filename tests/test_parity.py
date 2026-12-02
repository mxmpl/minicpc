"""Numerical parity with the CPC3 reference implementation (float64, converted weights, shared RNG seed)."""

import dataclasses

import torch
from cpc.criterion import CPCUnsupersivedCriterion
from cpc.model import ChannelNorm as CPC3ChannelNorm
from cpc.model import CPCModel
from cpc.transformers import MultiClassifierTransformerHead
from hypothesis import given
from hypothesis import strategies as st
from reference import CPC3_DOWNSAMPLING, build_cpc3, cpc3_args, cpc3_predictions, perturb_

from minicpc.config import CPCConfig
from minicpc.convert import cpc3_to_state_dict
from minicpc.loss import InfoNCELoss
from minicpc.model import CPC, ChannelNorm, Predictor

ATOL = 1e-10


def converted(
    cfg: CPCConfig, seed: int = 0, **args_overrides: object
) -> tuple[CPC, CPCModel, CPCUnsupersivedCriterion]:
    """CPC3 model and criterion with perturbed random weights, and the minicpc model with converted weights."""
    torch.manual_seed(seed)
    cpc3_model, cpc3_crit = build_cpc3(cpc3_args(cfg, **args_overrides))
    perturb_(cpc3_model, cpc3_crit, seed=seed)
    model = CPC(cfg)
    model.load_state_dict(
        cpc3_to_state_dict({"gEncoder": cpc3_model.state_dict(), "cpcCriterion": cpc3_crit.state_dict()})
    )
    return model.double().eval(), cpc3_model.double().eval(), cpc3_crit.double().eval()


@st.composite
def architectures(draw: st.DrawFn) -> CPCConfig:
    num_predictions = draw(st.integers(1, 6))
    num_frames = draw(st.integers(num_predictions + 1, num_predictions + 12))
    return CPCConfig(
        hidden_size=8 * draw(st.integers(1, 4)),
        window_size=num_frames * CPC3_DOWNSAMPLING,
        num_predictions=num_predictions,
        num_lstm_layers=draw(st.integers(1, 2)),
    )


@given(
    num_channels=st.integers(2, 64),
    batch_size=st.integers(1, 3),
    length=st.integers(1, 20),
    seed=st.integers(0, 2**32 - 1),
)
def test_channel_norm(num_channels: int, batch_size: int, length: int, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch_size, num_channels, length, generator=generator, dtype=torch.float64) * 3 + 1
    weight = torch.randn(num_channels, generator=generator, dtype=torch.float64)
    bias = torch.randn(num_channels, generator=generator, dtype=torch.float64)
    ours, ref = ChannelNorm(num_channels).double(), CPC3ChannelNorm(num_channels).double()
    assert ref.weight is not None
    assert ref.bias is not None
    with torch.no_grad():
        ours.weight.copy_(weight)
        ours.bias.copy_(bias)
        ref.weight.copy_(weight.view(1, -1, 1))
        ref.bias.copy_(bias.view(1, -1, 1))
    torch.testing.assert_close(ours(x), ref(x), atol=ATOL, rtol=0)


@given(
    num_heads=st.sampled_from([1, 2, 4, 8]),
    head_dim=st.integers(1, 4),
    num_predictions=st.integers(1, 5),
    block_size=st.integers(1, 24),
    data=st.data(),
)
def test_predictor(num_heads: int, head_dim: int, num_predictions: int, block_size: int, data: st.DataObject) -> None:
    """Including inputs shorter than the block size (CPC3 pads them, minicpc slices the relative positions)."""
    seq_len = data.draw(st.integers(1, block_size), label="seq_len")
    hidden = num_heads * head_dim
    torch.manual_seed(0)
    ref = MultiClassifierTransformerHead(
        num_predictions, sizeSeq=block_size, dmodel=hidden, dout=hidden, dff=32, nheads=num_heads
    )
    perturb_(ref)
    ref = ref.double().eval()
    ours = Predictor(hidden, num_predictions, block_size, 0.1, 32, num_heads).double().eval()
    criterion_state = {f"wPrediction.predictor.0.{key}": value for key, value in ref.state_dict().items()}
    predictor_state = {
        key.removeprefix("predictor."): value
        for key, value in cpc3_to_state_dict({"gEncoder": {}, "cpcCriterion": criterion_state}).items()
    }
    ours.load_state_dict(predictor_state)
    x = torch.randn(2, seq_len, hidden, dtype=torch.float64, requires_grad=True)
    out_ours, out_ref = ours(x), ref(x)
    torch.testing.assert_close(out_ours, out_ref, atol=ATOL, rtol=0)
    (grad_ours,) = torch.autograd.grad(out_ours.square().sum(), x)
    (grad_ref,) = torch.autograd.grad(out_ref.square().sum(), x)
    torch.testing.assert_close(grad_ours, grad_ref, atol=ATOL, rtol=0)


@given(cfg=architectures(), batch_size=st.integers(1, 3), seed=st.integers(0, 2**32 - 1))
def test_forward(cfg: CPCConfig, batch_size: int, seed: int) -> None:
    """Latents, contextual features and predictions."""
    model, cpc3_model, cpc3_crit = converted(cfg, seed=seed % 1000)
    x = torch.randn(batch_size, 1, cfg.window_size, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        context, latent, _ = cpc3_model(x, None)
        predictions, latent_future = model(x, x)
        ref_predictions = cpc3_predictions(cpc3_crit, context)
        torch.testing.assert_close(latent_future, latent, atol=ATOL, rtol=0)
        torch.testing.assert_close(model.extract_features(x)[-1], context, atol=ATOL, rtol=0)
        torch.testing.assert_close(predictions, ref_predictions, atol=ATOL, rtol=0)


@given(cfg=architectures(), batch_size=st.integers(1, 3), negatives=st.integers(1, 16), seed=st.integers(0, 2**32 - 1))
def test_loss_and_gradients(cfg: CPCConfig, batch_size: int, negatives: int, seed: int) -> None:
    """Same negatives as CPC3 when its global RNG and our generator share a seed; same losses, accuracies and
    gradients of all the weights."""
    model, cpc3_model, cpc3_crit = converted(cfg, seed=seed % 1000, negativeSamplingExt=negatives)
    x = torch.randn(batch_size, 1, cfg.window_size, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))

    predictions, latent = model(x, x)
    losses, accuracies = InfoNCELoss(
        group_size=batch_size, num_predictions=cfg.num_predictions, num_negatives=negatives
    )(predictions, latent, torch.Generator().manual_seed(seed))
    losses.sum().backward()

    torch.manual_seed(seed)
    context, encoded, _ = cpc3_model(x, None)
    ref_losses, ref_accuracies = cpc3_crit(context, encoded, None)
    ref_losses.sum().backward()

    torch.testing.assert_close(losses, ref_losses.squeeze(0), atol=ATOL, rtol=0)
    torch.testing.assert_close(accuracies, ref_accuracies.squeeze(0).to(accuracies.dtype), atol=1e-12, rtol=0)
    ref_grads = cpc3_to_state_dict(
        {
            "gEncoder": {name: p.grad for name, p in cpc3_model.named_parameters()},
            "cpcCriterion": {name: p.grad for name, p in cpc3_crit.named_parameters()},
        }
    )
    grads = {name: p.grad for name, p in model.named_parameters()}
    assert grads.keys() == ref_grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(grad, ref_grads[name], atol=1e-8, rtol=1e-8, msg=lambda m, n=name: f"{n}: {m}")


def test_float32_default_recipe() -> None:
    """Full-size CPC3 recipe architecture in float32 (rounding only)."""
    cfg = dataclasses.replace(CPCConfig(), window_size=40 * CPC3_DOWNSAMPLING)
    model, cpc3_model, cpc3_crit = converted(cfg)
    model, cpc3_model, cpc3_crit = model.float(), cpc3_model.float(), cpc3_crit.float()
    x = torch.randn(2, 1, cfg.window_size)
    with torch.no_grad():
        context, latent, _ = cpc3_model(x, None)
        predictions, latent_future = model(x, x)
        ref_predictions = cpc3_predictions(cpc3_crit, context)
    torch.testing.assert_close(latent_future, latent, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(predictions, ref_predictions, atol=1e-3, rtol=1e-3)
