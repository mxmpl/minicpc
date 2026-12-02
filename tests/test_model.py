import dataclasses
import functools
import http.server
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from minicpc.config import Config, CPCConfig
from minicpc.model import CONFIG_FILE, CPC, MultiHeadAttention, Predictor, relative_shift
from minicpc.registry import PRETRAINED, Pretrained, resolve_pretrained


@given(batch=st.integers(1, 3), length=st.integers(1, 12), seed=st.integers(0, 2**32 - 1))
def test_relative_shift(batch: int, length: int, seed: int) -> None:
    x = torch.randn(batch, length, length, generator=torch.Generator().manual_seed(seed))
    out = relative_shift(x)
    assert out.shape == x.shape
    for i in range(length):
        for j in range(i + 1):
            assert torch.equal(out[:, i, j], x[:, i, length - 1 - (i - j)])


@given(
    num_heads=st.sampled_from([1, 2, 4]),
    block_size=st.integers(2, 16),
    data=st.data(),
)
def test_attention_is_causal(num_heads: int, block_size: int, data: st.DataObject) -> None:
    """Changing the input after step t does not change the output up to t."""
    seq_len = data.draw(st.integers(2, block_size), label="seq_len")
    t = data.draw(st.integers(0, seq_len - 2), label="t")
    attention = MultiHeadAttention(4 * num_heads, 4 * num_heads, num_heads, 0.0, block_size).eval()
    x = torch.randn(2, seq_len, 4 * num_heads)
    y = x.clone()
    y[:, t + 1 :] = torch.randn_like(y[:, t + 1 :])
    with torch.no_grad():
        torch.testing.assert_close(attention(x)[:, : t + 1], attention(y)[:, : t + 1])
        assert not torch.allclose(attention(x)[:, t + 1 :], attention(y)[:, t + 1 :])


def test_attention_rejects_long_inputs() -> None:
    attention = MultiHeadAttention(8, 8, 2, 0.0, block_size=4)
    with pytest.raises(AssertionError, match="block size"):
        attention(torch.randn(1, 5, 8))


@given(num_predictions=st.integers(1, 4), seq_len=st.integers(1, 10))
def test_predictor_shape(num_predictions: int, seq_len: int) -> None:
    predictor = Predictor(16, num_predictions, 10, 0.1, 32, 4)
    assert predictor(torch.randn(3, seq_len, 16)).shape == (3, seq_len, num_predictions, 16)


@pytest.mark.parametrize(
    "cfg",
    [CPCConfig(), CPCConfig(hidden_size=32, window_size=3200, num_predictions=4, num_lstm_layers=1)],
    ids=["default", "small"],
)
def test_shapes(cfg: CPCConfig) -> None:
    model = CPC(cfg).eval()
    assert model.downsampling_factor == 160
    num_frames = cfg.window_size // 160
    x = torch.randn(2, 1, cfg.window_size)
    with torch.no_grad():
        predictions, latent = model(x, x)
        assert predictions.shape == (2, num_frames - cfg.num_predictions, cfg.num_predictions, cfg.hidden_size)
        assert latent.shape == (2, num_frames, cfg.hidden_size)
        layers = model.extract_features(x)
        assert len(layers) == 1 + cfg.num_lstm_layers
        assert all(layer.shape == (2, num_frames, cfg.hidden_size) for layer in layers)
        torch.testing.assert_close(layers[0], model.encoder(x).permute(0, 2, 1))
        torch.testing.assert_close(layers[-1], model.auto_regressive(model.encoder(x).permute(0, 2, 1))[0])


def test_past_and_future_are_separate(tiny_config: CPCConfig) -> None:
    """Predictions depend only on the past, latents only on the future."""
    model = CPC(tiny_config).eval()
    past, future = torch.randn(2, 2, 1, tiny_config.window_size).unbind(0)
    with torch.no_grad():
        predictions, latent = model(past, future)
        other_predictions, other_latent = model(past, torch.randn_like(future))
        torch.testing.assert_close(predictions, other_predictions)
        assert not torch.allclose(latent, other_latent)
        other_predictions, other_latent = model(torch.randn_like(past), future)
        torch.testing.assert_close(latent, other_latent)
        assert not torch.allclose(predictions, other_predictions)


def test_encode_once(tiny_config: CPCConfig) -> None:
    """Without a separate future, the past is encoded once and used as the future: same as model(x, x)."""
    model = CPC(tiny_config).double().eval()
    x = torch.randn(3, 1, tiny_config.window_size, dtype=torch.float64)
    with torch.no_grad():
        predictions, latent = model(x)
        expected_predictions, expected_latent = model(x, x)
    torch.testing.assert_close(predictions, expected_predictions, atol=1e-12, rtol=0)
    torch.testing.assert_close(latent, expected_latent, atol=1e-12, rtol=0)
    with pytest.raises(AssertionError):
        model(torch.randn(1, 1, tiny_config.window_size + 160))


def test_batch_independence(tiny_config: CPCConfig) -> None:
    model = CPC(tiny_config).eval()
    x = torch.randn(3, 1, tiny_config.window_size)
    with torch.no_grad():
        predictions, latent = model(x, x)
        single_predictions, single_latent = model(x[1:2], x[1:2])
    torch.testing.assert_close(predictions[1:2], single_predictions, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(latent[1:2], single_latent, atol=1e-5, rtol=1e-5)


def test_wrong_window_size(tiny_config: CPCConfig) -> None:
    model = CPC(tiny_config)
    x = torch.randn(1, 1, tiny_config.window_size + 160)
    with pytest.raises(AssertionError):
        model(x, x)


@pytest.mark.parametrize("training", [False, True])
def test_dropout_only_in_training(training: bool, tiny_config: CPCConfig) -> None:
    model = CPC(tiny_config).train(training)
    x = torch.randn(2, 1, tiny_config.window_size)
    with torch.no_grad():
        same = torch.equal(model(x, x)[0], model(x, x)[0])
    assert same != training


def test_prediction_dropout(tiny_config: CPCConfig) -> None:
    """Dropout on the predictions, in training only: each value is either zeroed or scaled by 1 / (1 - p)."""
    p = 0.5
    model = CPC(dataclasses.replace(tiny_config, predictor_dropout=0.0, predictor_output_dropout=p))
    x = torch.randn(4, 1, tiny_config.window_size)
    with torch.no_grad():
        reference = model.eval()(x, x)[0]
        torch.manual_seed(0)
        dropped = model.train()(x, x)[0]
    zeroed = dropped == 0
    assert 0.4 < zeroed.float().mean().item() < 0.6
    torch.testing.assert_close(dropped[~zeroed], reference[~zeroed] / (1 - p))


def test_prediction_dropout_does_not_change_weights(tiny_config: CPCConfig) -> None:
    with_dropout = CPC(dataclasses.replace(tiny_config, predictor_output_dropout=0.5))
    assert with_dropout.state_dict().keys() == CPC(tiny_config).state_dict().keys()


def test_no_persistent_buffers(tiny_config: CPCConfig) -> None:
    """The causal mask is rebuilt at construction: state dicts only hold parameters."""
    model = CPC(tiny_config)
    assert model.state_dict().keys() == dict(model.named_parameters()).keys()


# from_pretrained (minicpc checkpoints)


def assert_same_weights(loaded: CPC, model: CPC) -> None:
    assert not loaded.training  # `from_pretrained` returns the model in eval mode
    assert loaded.cfg == model.cfg
    for (name, x), (_, y) in zip(loaded.state_dict().items(), model.state_dict().items(), strict=True):
        assert torch.equal(x, y), name


@pytest.fixture
def saved(tmp_path: Path, tiny_config: CPCConfig) -> tuple[CPC, Path]:
    model = CPC(tiny_config)
    torch.save(model.state_dict(), tmp_path / "epoch_1.pt")
    cfg = Config(run_dir=str(tmp_path), train_manifest="train.csv", val_manifest="val.csv", model=tiny_config)
    (tmp_path / CONFIG_FILE).write_text(json.dumps(dataclasses.asdict(cfg)), encoding="utf-8")
    return model, tmp_path


def test_from_pretrained_full_config(saved: tuple[CPC, Path]) -> None:
    model, path = saved
    assert_same_weights(CPC.from_pretrained(path / "epoch_1.pt"), model)


def test_from_pretrained_model_config(saved: tuple[CPC, Path]) -> None:
    model, path = saved
    (path / CONFIG_FILE).write_text(json.dumps(dataclasses.asdict(model.cfg)), encoding="utf-8")
    assert_same_weights(CPC.from_pretrained(str(path / "epoch_1.pt")), model)


def test_from_pretrained_training_checkpoint(saved: tuple[CPC, Path]) -> None:
    model, path = saved
    torch.save({"model": model.state_dict(), "epoch": 1, "step": 10}, path / "checkpoint.pt")
    assert_same_weights(CPC.from_pretrained(path / "checkpoint.pt"), model)


def test_from_pretrained_overrides(saved: tuple[CPC, Path]) -> None:
    model, path = saved
    loaded = CPC.from_pretrained(path / "epoch_1.pt", predictor_dropout=0.0)
    assert loaded.cfg == dataclasses.replace(model.cfg, predictor_dropout=0.0)
    with pytest.raises(RuntimeError, match="size mismatch"):
        CPC.from_pretrained(path / "epoch_1.pt", hidden_size=16)


def test_from_pretrained_without_config(tmp_path: Path) -> None:
    model = CPC()
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    with pytest.warns(UserWarning, match="default model config"):
        assert_same_weights(CPC.from_pretrained(tmp_path / "weights.pt"), model)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # ruff: ignore[builtin-argument-shadowing]
        pass


@pytest.fixture
def http_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Path]]:
    """Serve `tmp_path / "www"` over HTTP; the torch hub cache is redirected to `tmp_path / "hub"`."""
    root = tmp_path / "www"
    root.mkdir()
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "hub"))
    handler = functools.partial(QuietHandler, directory=root)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{server.server_address[1]}", root
        server.shutdown()


def test_from_pretrained_url(saved: tuple[CPC, Path], http_root: tuple[str, Path], tmp_path: Path) -> None:
    model, path = saved
    url, root = http_root
    for name in ("epoch_1.pt", CONFIG_FILE):
        (root / "run").mkdir(exist_ok=True)
        (root / "run" / name).write_bytes((path / name).read_bytes())
    assert_same_weights(CPC.from_pretrained(f"{url}/run/epoch_1.pt"), model)
    cached = list((tmp_path / "hub").rglob("*epoch_1.pt"))
    assert len(cached) == 1
    assert cached[0].name.endswith("-epoch_1.pt")  # Prefixed by a hash of the URL


def test_from_pretrained_url_without_config(http_root: tuple[str, Path]) -> None:
    url, root = http_root
    model = CPC()
    torch.save(model.state_dict(), root / "weights.pt")
    with pytest.warns(UserWarning, match="default model config"):
        assert_same_weights(CPC.from_pretrained(f"{url}/weights.pt"), model)


# Registry of pretrained models


def test_registry() -> None:
    for name, entry in PRETRAINED.items():
        assert entry.url.startswith("https://")
        assert resolve_pretrained(name) == entry.url
    for path in ("epoch_1.pt", Path("librilight-60k"), "https://example.com/a.pt"):
        assert resolve_pretrained(path) is path


def test_from_pretrained_name(
    saved: tuple[CPC, Path], http_root: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    model, path = saved
    url, root = http_root
    for name in ("epoch_1.pt", CONFIG_FILE):
        (root / name).write_bytes((path / name).read_bytes())
    monkeypatch.setitem(PRETRAINED, "tiny", Pretrained(f"{url}/epoch_1.pt", "test"))
    assert_same_weights(CPC.from_pretrained("tiny"), model)
