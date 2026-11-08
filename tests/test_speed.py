"""Speed options (PLAN.md, Phase 5): precision resolution, and CUDA-only checks of autocast, GradScaler and compile."""

import dataclasses
import math
from collections.abc import Iterator
from pathlib import Path

import orjson
import pytest
import torch
from conftest import TINY, MakeCorpus

from fastcpc.config import Config
from fastcpc.model import CPC
from fastcpc.train import CHECKPOINT_FILE, autocast_dtype, train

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
        workdir=str(tmp_path / "run"),
        train_manifest=str(make_corpus({"a": [6 * 3200, 5 * 3200], "b": [7 * 3200]}, name="train.csv")),
        val_manifest=str(make_corpus({"v": [8 * 3200]}, name="val.csv")),
        model=TINY,
        negative_samples=8,
        batch_size=2,
        num_epochs=2,
        augment_past=False,
        num_workers=0,
        log_interval=1,
        save_interval=3,
    )


@needs_cuda
@pytest.mark.slow
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@pytest.mark.parametrize("compile", [False, True])
def test_cuda_training(cfg: Config, precision: str, compile: bool) -> None:
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("no native bf16")
    cfg = dataclasses.replace(cfg, precision=precision, compile=compile)
    train(cfg)
    logs = [orjson.loads(line) for line in (cfg.dir / "train.jsonl").read_bytes().splitlines()]
    assert logs
    assert all(math.isfinite(log["loss"]) for log in logs)
    assert all(("grad_scale" in log) == (precision == "fp16") for log in logs)
    checkpoint = torch.load(cfg.dir / CHECKPOINT_FILE, weights_only=True)
    assert bool(checkpoint["scaler"]) == (precision == "fp16")
    assert all(not key.startswith("_orig_mod") for key in checkpoint["model"])  # Compiled in place

    train(dataclasses.replace(cfg, num_epochs=3))  # Resume, with the scaler state for fp16
    assert torch.load(cfg.dir / CHECKPOINT_FILE, weights_only=True)["epoch"] == 3


@pytest.fixture
def strict_fp32() -> Iterator[None]:
    """No TF32 (cuDNN default, and `train` enables it for matmuls): eager and compiled kernels round it differently,
    up to ~1e-3."""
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
