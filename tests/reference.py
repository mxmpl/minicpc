"""Build CPC3 reference models (from the `tests/CPC3` submodule) in the configuration supported by minicpc."""

import json
from pathlib import Path
from typing import Any

import cpc.criterion.criterion as cpc3_criterion
import torch
from cpc.cpc_default_config import get_default_cpc_config
from cpc.criterion import CPCUnsupersivedCriterion
from cpc.feature_loader import save_checkpoint
from cpc.model import CPCAR, CPCEncoder, CPCModel
from torch import Tensor, nn

from minicpc.config import CPCConfig

__all__ = ["CPC3_DOWNSAMPLING", "build_cpc3", "cpc3_args", "cpc3_predictions", "perturb_", "save_cpc3_checkpoint"]

CPC3_DOWNSAMPLING = 160


class _CPUTorch:
    """`torch` for the CPC3 criterion module, which hardcodes `device="cuda"` for its loss weights."""

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)

    @staticmethod
    def ones(*size: Any, device: Any = None, **kwargs: Any) -> Tensor:  # ruff: ignore[unused-static-method-parameter]
        return torch.ones(*size, **kwargs)


cpc3_criterion.torch = _CPUTorch()  # ty: ignore[invalid-assignment]


def cpc3_args(cfg: CPCConfig, **overrides: Any) -> dict[str, Any]:
    """Full CPC3 arguments (as in `checkpoint_args.json`) of the CPC3 recipe, with the architecture of `cfg`."""
    args = vars(get_default_cpc_config()) | {
        "hiddenEncoder": cfg.hidden_size,
        "hiddenGar": cfg.hidden_size,
        "nPredicts": cfg.num_predictions,
        "sizeWindow": cfg.window_size,
        "nLevelsGRU": cfg.num_lstm_layers,
        "multihead_rnn": True,
        "schedulerRamp": 10,
        "samplingType": "samespeaker",
    }
    return args | overrides


def build_cpc3(args: dict[str, Any]) -> tuple[CPCModel, CPCUnsupersivedCriterion]:
    """Same construction as CPC3 `train.py` / `feature_loader.py` for LSTM models with an unsupervised criterion."""
    encoder = CPCEncoder(args["hiddenEncoder"], args["normMode"])
    ar = CPCAR(
        args["hiddenEncoder"],
        args["hiddenGar"],
        args["samplingType"] == "sequential",
        args["nLevelsGRU"],
        mode=args["arMode"],
        reverse=args["cpc_mode"] == "reverse",
    )
    criterion = CPCUnsupersivedCriterion(
        args["nPredicts"],
        args["hiddenGar"],
        args["hiddenEncoder"],
        args["negativeSamplingExt"],
        mode=args["cpc_mode"],
        rnnMode=args["rnnMode"],
        dropout=args["dropout"],
        sizeInputSeq=args["sizeWindow"] // CPC3_DOWNSAMPLING,
        multihead_rnn=args["multihead_rnn"],
        transformer_pruning=args["transformer_pruning"],
        n_skipped=args["n_skipped"],
        growth_rate=args["growth_rate"],
        inflection_point_x=args["inflection_point_x"],
    )
    return CPCModel(encoder, ar), criterion


def cpc3_predictions(criterion: Any, context: Tensor) -> Tensor:
    """Output of the CPC3 prediction network (before the scores against the candidates)."""
    return criterion.wPrediction.predictor(context[:, : -criterion.nPredicts])


@torch.no_grad()
def perturb_(*modules: nn.Module, seed: int = 0, scale: float = 0.1) -> None:
    """Add noise to all parameters, so that norms and biases are not at their (ones, zeros) initialization."""
    generator = torch.Generator().manual_seed(seed)
    for module in modules:
        for param in module.parameters():
            param.add_(scale * torch.randn(param.shape, generator=generator, dtype=param.dtype))


def save_cpc3_checkpoint(
    directory: Path, model: CPCModel, criterion: CPCUnsupersivedCriterion | None, args: dict[str, Any], epoch: int = 0
) -> Path:
    """Save as CPC3 does: `checkpoint_{epoch}.pt` and `checkpoint_args.json`. Without criterion: old layout."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"checkpoint_{epoch}.pt"
    if criterion is None:
        torch.save({"weights": model.state_dict(), "config": args}, path)
        return path
    optimizer = torch.optim.Adam([*model.parameters(), *criterion.parameters()])
    save_checkpoint(model.state_dict(), criterion.state_dict(), optimizer.state_dict(), model.state_dict(), path)
    (directory / "checkpoint_args.json").write_text(json.dumps(args, indent=2), encoding="utf-8")
    return path
