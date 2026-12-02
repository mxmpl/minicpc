import dataclasses
import tomllib
from os import PathLike
from pathlib import Path
from typing import Any, Literal

__all__ = ["CONFIG_FILE", "CPCConfig", "Config", "read_config"]

CONFIG_FILE = "config.json"


@dataclasses.dataclass(frozen=True)
class CPCConfig:
    """Architecture of `CPC`. Defaults follow the CPC3 recipe (2-layer LSTM, multihead predictor)."""

    hidden_size: int = 256
    window_size: int = 20480
    num_predictions: int = 12
    num_lstm_layers: int = 2
    predictor_ffn_dim: int = 2048
    predictor_num_heads: int = 8
    predictor_dropout: float = 0.1  # In the attention and feed-forward layers of the predictor
    predictor_output_dropout: float = 0.0  # On the predictions (CPC3 `--dropout`: 0.5)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CPCConfig":
        """Model configuration from a full training configuration (with a "model" entry) or a bare model one."""
        return cls(**data.get("model", data))


@dataclasses.dataclass(frozen=True)
class Config:
    run_dir: str
    train_manifest: str
    val_manifest: str
    seed: int = 1234
    model: CPCConfig = dataclasses.field(default_factory=CPCConfig)

    # Loss
    num_negatives: int = 128
    group_size: int = 8  # Windows of one speaker that draw their negatives among themselves

    # Optimization
    learning_rate: float = 2e-4
    lr_warmup_epochs: int = 10  # LR is multiplied by min(1, (epoch + 1) / lr_warmup_epochs), as in CPC3
    batch_size: int = 64  # Global: split evenly over the GPUs with DDP
    num_epochs: int = 200

    # Speed (CUDA only, ignored on CPU)
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    compile: bool = True

    # Data
    augment_past: bool = False
    random_offset: bool = True  # Shift all training windows by a random offset in [0, window_size // 2] each epoch
    num_workers: int = 8

    # Logging and checkpointing
    log_interval_steps: int = 1000
    save_interval_steps: int = 5000
    val_interval_epochs: int = 5
    profile_at_step: int = 1000  # Chrome trace of a few steps from this one

    def __post_init__(self) -> None:
        if self.precision not in {"auto", "bf16", "fp16", "fp32"}:
            raise ValueError(f"precision must be auto, bf16, fp16 or fp32, got {self.precision!r}")
        if self.group_size < 1 or self.batch_size % self.group_size:
            raise ValueError(f"group_size must divide batch_size ({self.batch_size}), got {self.group_size}")
        if self.val_interval_epochs < 1:
            raise ValueError(f"val_interval_epochs must be >= 1, got {self.val_interval_epochs}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        data = data | {"model": CPCConfig(**data.get("model", {}))}
        return cls(**data)


def read_config(path: str | PathLike) -> Config:
    """Read a TOML training configuration. The model configuration is in the optional `[model]` table."""
    return Config.from_dict(tomllib.loads(Path(path).read_text(encoding="utf-8")))
