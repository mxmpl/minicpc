import dataclasses
from pathlib import Path

import pytest

from minicpc.config import Config, CPCConfig, read_config

ROOT = Path(__file__).parents[1]


def test_read_config(tmp_path: Path) -> None:
    path = tmp_path / "cpc.toml"
    path.write_text(
        """
run_dir = "run"
train_manifest = "train.csv"
val_manifest = "val.csv"
batch_size = 8
learning_rate = 1e-3

[model]
hidden_size = 64
num_lstm_layers = 1
""",
        encoding="utf-8",
    )
    cfg = read_config(path)
    assert cfg == Config(
        run_dir="run",
        train_manifest="train.csv",
        val_manifest="val.csv",
        batch_size=8,
        learning_rate=1e-3,
        model=CPCConfig(hidden_size=64, num_lstm_layers=1),
    )


def test_read_config_without_model_table(tmp_path: Path) -> None:
    path = tmp_path / "cpc.toml"
    path.write_text('run_dir = "w"\ntrain_manifest = "t.csv"\nval_manifest = "v.csv"\n', encoding="utf-8")
    assert read_config(path).model == CPCConfig()


@pytest.mark.parametrize(("table", "key"), [("", "unknown_option"), ("[model]\n", "hidden")])
def test_read_config_unknown_key(tmp_path: Path, table: str, key: str) -> None:
    path = tmp_path / "cpc.toml"
    path.write_text(
        f'run_dir = "w"\ntrain_manifest = "t.csv"\nval_manifest = "v.csv"\n{table}{key} = 1\n', encoding="utf-8"
    )
    with pytest.raises(TypeError, match=key):
        read_config(path)


@pytest.mark.parametrize("name", ["cpc-small", "cpc-big"])
def test_shipped_configs_without_augmentation(name: str) -> None:
    assert not read_config(ROOT / "configs" / f"{name}.toml").augment_past


def test_small_config() -> None:
    cfg = read_config(ROOT / "configs" / "cpc-small.toml")
    assert cfg.batch_size == 64
    assert cfg.model == CPCConfig()


def test_big_config() -> None:
    """ZeroSpeech 2021 CPC-big: 512 hidden, 4-layer LSTM, batch 512 (16 per GPU x 32 GPUs), prediction dropout.
    `batch_size` is global: on one GPU (it fits on an H100), the whole batch of 512 is on that GPU, in groups of 16
    windows of one speaker that draw their negatives among themselves. 50 epochs: the released checkpoint is from
    epoch 32."""
    cfg = read_config(ROOT / "configs" / "cpc-big.toml")
    assert (cfg.batch_size, cfg.num_epochs, cfg.group_size) == (512, 50, 16)
    assert cfg.model == CPCConfig(hidden_size=512, num_lstm_layers=4, predictor_output_dropout=0.5)


def test_recipe_defaults() -> None:
    """CPC3 recipe: lr 2e-4, ramp over 10 epochs, no clipping, 128 negatives, batch 64 (8 per GPU x 8 GPUs), so
    groups of 8 windows of one speaker drawing their negatives among themselves."""
    cfg = Config(run_dir="w", train_manifest="t", val_manifest="v")
    assert (cfg.learning_rate, cfg.lr_warmup_epochs, cfg.batch_size, cfg.num_negatives) == (2e-4, 10, 64, 128)
    assert cfg.group_size == 8
    assert not hasattr(cfg, "max_grad_norm")  # No clipping at all, the norm is only logged
    assert cfg.model == CPCConfig(
        hidden_size=256,
        window_size=20480,
        num_predictions=12,
        num_lstm_layers=2,
        predictor_num_heads=8,
        predictor_dropout=0.1,
    )


def test_model_config_from_dict() -> None:
    model = CPCConfig(hidden_size=32)
    full = dataclasses.asdict(Config(run_dir="w", train_manifest="t", val_manifest="v", model=model))
    assert CPCConfig.from_dict(full) == model
    assert CPCConfig.from_dict(dataclasses.asdict(model)) == model


def test_config_from_dict() -> None:
    cfg = Config(run_dir="w", train_manifest="t", val_manifest="v", model=CPCConfig(hidden_size=32))
    assert Config.from_dict(dataclasses.asdict(cfg)) == cfg
    assert Config.from_dict({"run_dir": "w", "train_manifest": "t", "val_manifest": "v"}).model == CPCConfig()


def test_speed_defaults() -> None:
    cfg = Config(run_dir="w", train_manifest="t", val_manifest="v")
    assert (cfg.precision, cfg.compile) == ("auto", True)


def test_invalid_precision() -> None:
    with pytest.raises(ValueError, match="precision"):
        Config(run_dir="w", train_manifest="t", val_manifest="v", precision="fp8")  # ty: ignore[invalid-argument-type]


def test_max_grad_norm_is_rejected(tmp_path: Path) -> None:
    """Gradient clipping was removed: old configurations fail loudly instead of silently not clipping."""
    path = tmp_path / "cpc.toml"
    path.write_text('run_dir = "w"\ntrain_manifest = "t"\nval_manifest = "v"\nmax_grad_norm = 1.0\n', encoding="utf-8")
    with pytest.raises(TypeError, match="max_grad_norm"):
        read_config(path)


@pytest.mark.parametrize("group_size", [0, 5])
def test_invalid_group_size(group_size: int) -> None:
    with pytest.raises(ValueError, match="group_size must divide batch_size"):
        Config(run_dir="w", train_manifest="t", val_manifest="v", batch_size=64, group_size=group_size)


def test_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        CPCConfig().hidden_size = 1  # ty: ignore[invalid-assignment]
