"""Conversion of CPC3 checkpoints, saved with CPC3's own models and `save_checkpoint`."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from reference import build_cpc3, cpc3_args, cpc3_predictions, perturb_, save_cpc3_checkpoint

from minicpc.config import CPCConfig
from minicpc.convert import UnsupportedCPC3CheckpointError, cpc3_config, cpc3_to_state_dict, is_cpc3_checkpoint
from minicpc.model import CPC

CFG = CPCConfig(hidden_size=32, window_size=3200, num_predictions=4, num_lstm_layers=2)


def cpc3_checkpoint(args: dict[str, Any]) -> dict[str, Any]:
    model, criterion = build_cpc3(args)
    return {"gEncoder": model.state_dict(), "cpcCriterion": criterion.state_dict()}


def test_cpc3_config_defaults() -> None:
    """CPC3 defaults (1-layer LSTM), with the multihead predictor of the recipe."""
    assert cpc3_config({"multihead_rnn": True}) == {
        "hidden_size": 256,
        "window_size": 20480,
        "num_predictions": 12,
        "num_lstm_layers": 1,
        "predictor_output_dropout": 0.0,
    }


@given(
    hidden=st.integers(1, 1024),
    window=st.integers(1, 100_000),
    predicts=st.integers(1, 32),
    layers=st.integers(1, 4),
)
def test_cpc3_config_mapping(hidden: int, window: int, predicts: int, layers: int) -> None:
    args = {
        "hiddenEncoder": hidden,
        "hiddenGar": hidden,
        "sizeWindow": window,
        "nPredicts": predicts,
        "nLevelsGRU": layers,
        "multihead_rnn": True,
        "learningRate": 1.0,  # Not an architecture option: ignored
    }
    assert cpc3_config(args) == {
        "hidden_size": hidden,
        "window_size": window,
        "num_predictions": predicts,
        "num_lstm_layers": layers,
        "predictor_output_dropout": 0.0,
    }


def test_cpc3_config_recipe() -> None:
    assert CPCConfig(**cpc3_config(cpc3_args(CPCConfig()))) == CPCConfig()


@pytest.mark.parametrize(("dropout", "expected"), [(False, 0.0), (True, 0.5)])
def test_cpc3_config_prediction_dropout(dropout: bool, expected: float) -> None:
    """CPC3 `--dropout` is nn.Dropout(p=0.5) on the predictions."""
    assert cpc3_config(cpc3_args(CFG, dropout=dropout))["predictor_output_dropout"] == expected


@pytest.mark.parametrize(
    "override",
    [
        {"arMode": "GRU"},
        {"arMode": "transformer"},
        {"normMode": "batchNorm"},
        {"encoder_type": "mfcc"},
        {"cpc_mode": "reverse"},
        {"cpc_mode": "bert"},
        {"rnnMode": "ffd"},
        {"multihead_rnn": False},
        {"abspos": True},
        {"hiddenGar": 128},
    ],
)
def test_cpc3_config_unsupported(override: dict[str, Any]) -> None:
    with pytest.raises(UnsupportedCPC3CheckpointError, match=next(iter(override))):
        cpc3_config(cpc3_args(CFG) | override)


@pytest.mark.parametrize("override", [{"multihead_rnn": False}, {"rnnMode": "ffd"}, {"abspos": True}])
def test_cpc3_config_predictor_options_without_predictor(override: dict[str, Any]) -> None:
    """Predictor options do not matter for checkpoints without a prediction network."""
    assert cpc3_config(cpc3_args(CFG) | override, with_predictor=False)["hidden_size"] == CFG.hidden_size


def test_cpc3_config_none_mode() -> None:
    assert cpc3_config(cpc3_args(CFG, cpc_mode="none"))["hidden_size"] == CFG.hidden_size


def test_is_cpc3_checkpoint() -> None:
    assert is_cpc3_checkpoint({"gEncoder": {}, "cpcCriterion": {}})
    assert is_cpc3_checkpoint({"weights": {}, "config": {}})
    assert not is_cpc3_checkpoint({"weights": {}})
    assert not is_cpc3_checkpoint(CPC(CFG).state_dict())
    assert not is_cpc3_checkpoint({"model": {}, "epoch": 1})
    with pytest.raises(UnsupportedCPC3CheckpointError, match="Not a CPC3 checkpoint"):
        cpc3_to_state_dict({"model": {}})


@pytest.mark.parametrize("num_lstm_layers", [1, 2, 3])
def test_converted_keys_and_shapes(num_lstm_layers: int) -> None:
    cfg = CPCConfig(hidden_size=32, window_size=3200, num_predictions=4, num_lstm_layers=num_lstm_layers)
    state_dict = cpc3_to_state_dict(cpc3_checkpoint(cpc3_args(cfg)))
    expected = CPC(cfg).state_dict()
    assert state_dict.keys() == expected.keys()
    for key, value in state_dict.items():
        assert value.shape == expected[key].shape, key


def test_converted_without_predictor() -> None:
    checkpoint = cpc3_checkpoint(cpc3_args(CFG))
    del checkpoint["cpcCriterion"]
    state_dict = cpc3_to_state_dict(checkpoint)
    assert state_dict.keys() == {key for key in CPC(CFG).state_dict() if not key.startswith("predictor.")}


def test_data_parallel_prefix() -> None:
    checkpoint = cpc3_checkpoint(cpc3_args(CFG))
    prefixed = {name: {f"module.{key}": value for key, value in part.items()} for name, part in checkpoint.items()}
    expected = cpc3_to_state_dict(checkpoint)
    converted = cpc3_to_state_dict(prefixed)
    assert converted.keys() == expected.keys()
    assert all(torch.equal(converted[key], expected[key]) for key in expected)


def test_qkv_concatenation() -> None:
    checkpoint = cpc3_checkpoint(cpc3_args(CFG))
    qkv = cpc3_to_state_dict(checkpoint)["predictor.multihead.qkv.weight"]
    for i, name in enumerate("qkv"):
        weight = checkpoint["cpcCriterion"][f"wPrediction.predictor.0.multihead.W{name}.weight"]
        assert torch.equal(qkv[i * CFG.hidden_size : (i + 1) * CFG.hidden_size], weight)


def test_cpc2_mask_embedding_dropped() -> None:
    """CPC2 (fork of CPC3) saves a masking embedding, only used in training."""
    checkpoint = cpc3_checkpoint(cpc3_args(CFG))
    expected = cpc3_to_state_dict(checkpoint)
    checkpoint["gEncoder"]["mask_emb"] = torch.rand(CFG.hidden_size)
    converted = cpc3_to_state_dict(checkpoint)
    assert converted.keys() == expected.keys()
    assert all(torch.equal(converted[key], expected[key]) for key in expected)


@pytest.mark.parametrize("part", ["gEncoder", "cpcCriterion"])
def test_unknown_keys(part: str) -> None:
    checkpoint = cpc3_checkpoint(cpc3_args(CFG))
    checkpoint[part]["unexpected.weight"] = torch.zeros(1)
    with pytest.raises(UnsupportedCPC3CheckpointError, match=r"unexpected\.weight"):
        cpc3_to_state_dict(checkpoint)


def test_unknown_predictor_key() -> None:
    checkpoint = cpc3_checkpoint(cpc3_args(CFG))
    checkpoint["cpcCriterion"]["wPrediction.predictor.0.extra.weight"] = torch.zeros(1)
    with pytest.raises(UnsupportedCPC3CheckpointError, match=r"extra\.weight"):
        cpc3_to_state_dict(checkpoint)


def without_last_linear(criterion: Any) -> Any:
    """CPC3 criterion as before commit 7866bb0: no `last_linear` in the predictor, i.e. `LayerNorm(x + y)`."""
    criterion.wPrediction.predictor[0].last_linear = torch.nn.Identity()
    return criterion


def test_converted_without_last_linear() -> None:
    torch.manual_seed(0)
    model, criterion = build_cpc3(cpc3_args(CFG))
    criterion = without_last_linear(criterion)
    assert not any("last_linear" in key for key in criterion.state_dict())
    state_dict = cpc3_to_state_dict({"gEncoder": model.state_dict(), "cpcCriterion": criterion.state_dict()})
    assert state_dict.keys() == CPC(CFG).state_dict().keys()
    assert torch.equal(state_dict["predictor.last_linear.weight"], torch.eye(CFG.hidden_size))
    assert torch.equal(state_dict["predictor.last_linear.bias"], torch.zeros(CFG.hidden_size))


@pytest.mark.parametrize("key", ["weight", "bias"])
def test_partial_last_linear(key: str) -> None:
    """Only a fully missing `last_linear` is filled in: half of it is an error, not an identity."""
    checkpoint = cpc3_checkpoint(cpc3_args(CFG))
    del checkpoint["cpcCriterion"][f"wPrediction.predictor.0.last_linear.{key}"]
    model = CPC(CFG)
    with pytest.raises(RuntimeError, match=f"last_linear.{key}"):
        model.load_state_dict(cpc3_to_state_dict(checkpoint))


def test_non_multihead_predictor() -> None:
    with pytest.raises(UnsupportedCPC3CheckpointError, match="single-layer multihead"):
        cpc3_to_state_dict(cpc3_checkpoint(cpc3_args(CFG, multihead_rnn=False)))


# from_pretrained on CPC3 checkpoints


@pytest.fixture
def cpc3_run(tmp_path: Path) -> tuple[Path, Any, Any, dict[str, Any]]:
    args = cpc3_args(CFG)
    torch.manual_seed(0)
    model, criterion = build_cpc3(args)
    perturb_(model, criterion)
    path = save_cpc3_checkpoint(tmp_path / "cpc3", model, criterion, args, epoch=7)
    return path, model.eval(), criterion.eval(), args


def assert_matches_cpc3(model: CPC, cpc3_model: Any, cpc3_criterion: Any | None) -> None:
    assert not model.training  # `from_pretrained` returns the model in eval mode
    x = torch.randn(2, 1, CFG.window_size)
    with torch.no_grad():
        context, latent, _ = cpc3_model(x, None)
        torch.testing.assert_close(model.extract_features(x)[-1], context, atol=1e-5, rtol=1e-5)
        predictions, latent_future = model(x, x)
        torch.testing.assert_close(latent_future, latent, atol=1e-5, rtol=1e-5)
        if cpc3_criterion is not None:
            reference = cpc3_predictions(cpc3_criterion, context)
            torch.testing.assert_close(predictions, reference, atol=1e-5, rtol=1e-5)


def test_from_pretrained_cpc3(cpc3_run: tuple[Path, Any, Any, dict[str, Any]]) -> None:
    path, cpc3_model, cpc3_criterion, _ = cpc3_run
    model = CPC.from_pretrained(path)
    assert model.cfg == CFG
    assert_matches_cpc3(model, cpc3_model, cpc3_criterion)


def test_from_pretrained_cpc3_explicit_args(cpc3_run: tuple[Path, Any, Any, dict[str, Any]], tmp_path: Path) -> None:
    path, cpc3_model, cpc3_criterion, args = cpc3_run
    args_path = tmp_path / "elsewhere.json"
    args_path.write_text(json.dumps(args), encoding="utf-8")
    (path.parent / "checkpoint_args.json").unlink()
    with pytest.raises(FileNotFoundError, match="cpc3_args"):
        CPC.from_pretrained(path)
    assert_matches_cpc3(CPC.from_pretrained(path, cpc3_args=args_path), cpc3_model, cpc3_criterion)


def test_from_pretrained_cpc3_overrides(cpc3_run: tuple[Path, Any, Any, dict[str, Any]]) -> None:
    path, *_ = cpc3_run
    assert not CPC.from_pretrained(path, predictor_dropout=0.0).cfg.predictor_dropout


def test_from_pretrained_cpc3_without_last_linear(tmp_path: Path) -> None:
    """Pre-7866bb0 checkpoints (e.g. ZeroSpeech 2021 baselines) give the same predictions as the CPC3 code then."""
    args = cpc3_args(CFG, dropout=True)
    torch.manual_seed(0)
    cpc3_model, criterion = build_cpc3(args)
    perturb_(cpc3_model, criterion)
    criterion = without_last_linear(criterion)
    path = save_cpc3_checkpoint(tmp_path, cpc3_model, criterion, args, epoch=3)
    model = CPC.from_pretrained(path)
    assert model.cfg == dataclasses.replace(CFG, predictor_output_dropout=0.5)
    assert_matches_cpc3(model, cpc3_model.eval(), criterion.eval())


def test_from_pretrained_cpc3_unsupported(tmp_path: Path) -> None:
    args = cpc3_args(CFG, arMode="GRU")
    model, criterion = build_cpc3(args)
    path = save_cpc3_checkpoint(tmp_path, model, criterion, args)
    with pytest.raises(UnsupportedCPC3CheckpointError, match="arMode"):
        CPC.from_pretrained(path)


def test_from_pretrained_old_layout(tmp_path: Path) -> None:
    """CPC_audio / libri-light layout: {"weights", "config"}, no prediction network."""
    args = cpc3_args(CFG, multihead_rnn=False)
    torch.manual_seed(0)
    cpc3_model, _ = build_cpc3(args)
    perturb_(cpc3_model)
    path = save_cpc3_checkpoint(tmp_path, cpc3_model, None, args)
    with pytest.warns(UserWarning, match="randomly initialized"):
        model = CPC.from_pretrained(path)
    assert model.cfg == CFG
    assert_matches_cpc3(model, cpc3_model.eval(), None)
