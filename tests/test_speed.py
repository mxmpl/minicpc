"""Speed options (PLAN.md, Phase 5): precision resolution, and CUDA-only checks of autocast, GradScaler and compile."""

import dataclasses
import math
from collections.abc import Iterator
from pathlib import Path

import orjson
import pytest
import torch
from conftest import TINY, MakeCorpus
from torch.nn.attention import SDPBackend, sdpa_kernel

from minicpc.config import Config, CPCConfig
from minicpc.model import CPC, Predictor
from minicpc.train import CHECKPOINT_FILE, autocast_dtype, train

CPU, CUDA = torch.device("cpu"), torch.device("cuda")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("precision", ["auto", "bf16", "fp16", "fp32"])
def test_cpu_is_always_fp32(precision: str) -> None:
    assert autocast_dtype(precision, CPU) is None


@pytest.mark.parametrize(("bf16_supported", "expected"), [(True, torch.bfloat16), (False, torch.float16)])
def test_auto_precision(monkeypatch: pytest.MonkeyPatch, bf16_supported: bool, expected: torch.dtype) -> None:
    """auto: bf16 if the GPU supports it natively (not by emulation, as on V100), else fp16."""
    calls = []

    def is_bf16_supported(*, including_emulation: bool = True) -> bool:
        calls.append(including_emulation)
        return bf16_supported

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", is_bf16_supported)
    assert autocast_dtype("auto", CUDA) == expected
    assert calls == [False]


def test_explicit_precision_on_cuda() -> None:
    assert autocast_dtype("bf16", CUDA) == torch.bfloat16
    assert autocast_dtype("fp16", CUDA) == torch.float16
    assert autocast_dtype("fp32", CUDA) is None


@pytest.fixture
def cfg(tmp_path: Path, make_corpus: MakeCorpus) -> Config:
    return Config(
        run_dir=str(tmp_path / "run"),
        train_manifest=str(make_corpus({"a": [6 * 3200, 5 * 3200], "b": [7 * 3200]}, name="train.csv")),
        val_manifest=str(make_corpus({"v": [8 * 3200]}, name="val.csv")),
        model=TINY,
        num_negatives=8,
        batch_size=2,
        group_size=2,
        num_epochs=2,
        augment_past=False,
        num_workers=0,
        log_interval_steps=1,
        save_interval_steps=3,
    )


@needs_cuda
@pytest.mark.slow
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@pytest.mark.parametrize("torch_compile", [False, True])
def test_cuda_training(cfg: Config, precision: str, torch_compile: bool) -> None:
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("no native bf16")
    cfg = dataclasses.replace(cfg, precision=precision, compile=torch_compile)
    settings = torch.get_float32_matmul_precision(), torch.backends.cudnn.benchmark
    train(cfg)
    assert (torch.get_float32_matmul_precision(), torch.backends.cudnn.benchmark) == settings  # Restored on exit
    logs = [orjson.loads(line) for line in (Path(cfg.run_dir) / "train.jsonl").read_bytes().splitlines()]
    assert logs
    assert all(math.isfinite(log["loss"]) for log in logs)
    assert all(("grad_scale" in log) == (precision == "fp16") for log in logs)
    checkpoint = torch.load(Path(cfg.run_dir) / CHECKPOINT_FILE, weights_only=True)
    assert bool(checkpoint["scaler"]) == (precision == "fp16")
    assert all(not key.startswith("_orig_mod") for key in checkpoint["model"])  # Compiled in place

    train(dataclasses.replace(cfg, num_epochs=3))  # Resume, with the scaler state for fp16
    assert torch.load(Path(cfg.run_dir) / CHECKPOINT_FILE, weights_only=True)["epoch"] == 3


@pytest.fixture
def strict_fp32() -> Iterator[None]:
    """No TF32 (on by default for cuDNN convolutions): eager and compiled kernels round it differently, up to ~1e-3."""
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


@needs_cuda
@pytest.mark.slow
@pytest.mark.usefixtures("strict_fp32")
def test_compiled_model_matches_eager() -> None:
    torch.manual_seed(0)
    model = CPC(TINY).to(CUDA).eval()
    x = torch.randn(3, 1, TINY.window_size, device=CUDA)
    with torch.no_grad():
        expected = model(x)
        model.encoder.compile()
        model.predictor.compile()
        actual = model(x)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=1e-4, rtol=1e-4)


def forward_backward(model: CPC, x: torch.Tensor, weights: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    """Outputs, and gradients of all parameters for a fixed random linear function of the outputs."""
    outputs = model(x, x)
    loss = sum((output * weight).sum() for output, weight in zip(outputs, weights, strict=True))
    return [output.detach() for output in outputs] + list(torch.autograd.grad(loss, list(model.parameters())))


@needs_cuda
@pytest.mark.usefixtures("strict_fp32")
@pytest.mark.parametrize("hidden_size", [32, 64])
def test_cuda_matches_cpu(hidden_size: int) -> None:
    """CUDA kernels (cuDNN LSTM, SDPA with the float relpos mask, fused layer norm) against the CPU reference, in
    fp32. Training mode, since cuDNN has no RNN backward in eval mode, without dropout to compare the same function.
    Errors relative to the norm of each tensor: fp32 summation order gives up to ~2.5e-5 (the relpos gradient), a
    wrong kernel gives ~1. Element-wise tolerances would flag single gradient entries that are close to zero."""
    cfg = dataclasses.replace(TINY, hidden_size=hidden_size, predictor_dropout=0.0)
    torch.manual_seed(0)
    model = CPC(cfg)
    x = torch.randn(3, 1, cfg.window_size)
    predictions, latent = model(x, x)
    weights = (torch.randn_like(predictions), torch.randn_like(latent))
    names = ["predictions", "latent"] + [name for name, _ in model.named_parameters()]
    expected = forward_backward(model, x, weights)
    actual = forward_backward(model.to(CUDA), x.to(CUDA), tuple(w.to(CUDA) for w in weights))
    errors = {
        name: ((a.cpu() - e).norm() / e.norm()).item() for name, a, e in zip(names, actual, expected, strict=True)
    }
    assert max(errors.values()) < 1e-4, errors


@needs_cuda
@pytest.mark.usefixtures("strict_fp32")
@pytest.mark.parametrize("hidden_size", [256, 512])  # cpc-small and cpc-big: head dimensions 32 and 64
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_memory_efficient_attention(hidden_size: int, dtype: torch.dtype) -> None:
    """The memory-efficient SDPA kernel accepts the float relpos mask at the
    real predictor sizes (116 frames), and matches the math kernel.
    Otherwise SDPA silently falls back to the math kernel, which materializes the attention."""
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("no native bf16")
    cfg = dataclasses.replace(CPCConfig(), hidden_size=hidden_size, predictor_dropout=0.0)
    seq_len = cfg.window_size // CPC(cfg).downsampling_factor - cfg.num_predictions
    torch.manual_seed(0)
    model = Predictor(
        hidden_size,
        cfg.num_predictions,
        seq_len,
        cfg.predictor_dropout,
        cfg.predictor_ffn_dim,
        cfg.predictor_num_heads,
    )
    model = model.to(CUDA)
    x = torch.randn(4, seq_len, hidden_size, device=CUDA, requires_grad=True)

    def run(backend: SDPBackend) -> list[torch.Tensor]:
        """With only `backend` allowed, SDPA raises instead of falling back to another kernel."""
        with sdpa_kernel(backend), torch.autocast("cuda", dtype, enabled=dtype != torch.float32):
            y = model(x)
        grads = torch.autograd.grad(y.float().square().mean(), [x, *model.parameters()])
        return [y.detach().float(), *grads]

    tolerance = 1e-4 if dtype == torch.float32 else 5e-2
    for a, e in zip(run(SDPBackend.EFFICIENT_ATTENTION), run(SDPBackend.MATH), strict=True):
        torch.testing.assert_close(a, e, atol=tolerance, rtol=tolerance)


@needs_cuda
@pytest.mark.usefixtures("strict_fp32")
@pytest.mark.parametrize("dtype", [None, torch.bfloat16, torch.float16])
def test_graphed_lstm_matches_eager(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype | None) -> None:
    """The CUDA-graphed LSTM gives the outputs and gradients of the eager one, and is replayed only for training
    batches of the captured shape: evaluation and other batch sizes run the eager LSTM."""
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("no native bf16")
    cfg = dataclasses.replace(TINY, predictor_dropout=0.0)
    torch.manual_seed(0)
    model = CPC(cfg).to(CUDA)
    x = torch.randn(4, 1, cfg.window_size, device=CUDA)
    with torch.no_grad():
        weights = tuple(torch.randn_like(output.float()) for output in model(x, x))

    def run(batch: torch.Tensor) -> list[torch.Tensor]:
        with torch.autocast("cuda", dtype or torch.float32, enabled=dtype is not None):
            outputs = model(batch, batch)
        loss = sum(
            (output.float() * weight[: len(batch)]).sum() for output, weight in zip(outputs, weights, strict=False)
        )
        return [output.detach().float() for output in outputs] + list(
            torch.autograd.grad(loss, list(model.parameters()))
        )

    expected = run(x)
    keys = model.state_dict().keys()
    model.graph_auto_regressive(4, dtype)
    assert model.state_dict().keys() == keys
    eager_calls = []
    eager_forward = model.auto_regressive.forward
    monkeypatch.setattr(model.auto_regressive, "forward", lambda *a: eager_calls.append(1) or eager_forward(*a))
    tolerance = 1e-5 if dtype is None else 1e-2
    for _ in range(2):  # Replays
        for a, e in zip(run(x), expected, strict=True):
            torch.testing.assert_close(a, e, atol=tolerance, rtol=tolerance)
    assert not eager_calls
    run(x[:2])
    assert len(eager_calls) == 1
    with torch.no_grad():
        model.eval()(x, x)
    assert len(eager_calls) == 2
