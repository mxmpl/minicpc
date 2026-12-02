"""Conversion of CPC3 checkpoints (https://github.com/bootphon/CPC3) to minicpc.

Two layouts are supported:
- CPC3 training checkpoints `checkpoint_{epoch}.pt`: {"gEncoder", "cpcCriterion", "optimizer", "best"},
  with the configuration in `checkpoint_args.json` in the same directory.
- Older CPC_audio / libri-light checkpoints: {"weights", "config"}. They have no prediction network.

Checkpoints from before CPC3 commit 7866bb0 (Oct 2020, e.g. the ZeroSpeech 2021 baselines) have no `last_linear` layer
in the predictor: it computed `LayerNorm(x + y)` instead of `LayerNorm(last_linear(x + y))`. The layer is then set to
the identity, which gives exactly the same predictions.
"""

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

__all__ = ["CPC3_ARGS_FILE", "cpc3_config", "cpc3_to_state_dict", "is_cpc3_checkpoint"]

CPC3_ARGS_FILE = "checkpoint_args.json"

# CPC3 defaults (cpc/cpc_default_config.py) for the options that change the architecture.
_CPC3_DEFAULTS = {
    "hiddenEncoder": 256,
    "hiddenGar": 256,
    "nPredicts": 12,
    "sizeWindow": 20480,
    "nLevelsGRU": 1,
    "arMode": "LSTM",
    "normMode": "layerNorm",
    "encoder_type": "cpc",
    "cpc_mode": None,
    "rnnMode": "transformer",
    "multihead_rnn": False,
    "abspos": False,
    "dropout": False,
}

_PREDICTOR_RENAMES = {
    "multihead.Wo.weight": "multihead.proj.weight",
    "multihead.Att.Krelpos": "multihead.relpos",
    "ffnetwork.lin1.weight": "fully_connected.0.weight",
    "ffnetwork.lin1.bias": "fully_connected.0.bias",
    "ffnetwork.lin2.weight": "fully_connected.3.weight",
    "ffnetwork.lin2.bias": "fully_connected.3.bias",
    "ln_ffnetwork.weight": "ln_fully_connected.weight",
    "ln_ffnetwork.bias": "ln_fully_connected.bias",
    "ln_multihead.weight": "ln_multihead.weight",
    "ln_multihead.bias": "ln_multihead.bias",
    "last_linear.weight": "last_linear.weight",
    "last_linear.bias": "last_linear.bias",
}
_PREDICTOR_DROPPED = {"multihead.Att.mask", "multihead.Att.z"}  # Constant buffers
_MODEL_DROPPED = {"mask_emb"}


class UnsupportedCPC3CheckpointError(ValueError):
    pass


def is_cpc3_checkpoint(checkpoint: Mapping[str, Any]) -> bool:
    return "gEncoder" in checkpoint or ("weights" in checkpoint and "config" in checkpoint)


def _strip_module_prefix(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {key.removeprefix("module."): value for key, value in state_dict.items()}


def cpc3_config(args: Mapping[str, Any], *, with_predictor: bool = True) -> dict[str, Any]:
    """Map CPC3 arguments to `CPC` keyword arguments. Raise if the architecture is not supported."""
    args = _CPC3_DEFAULTS | dict(args)
    expected: dict[str, str | bool] = {"arMode": "LSTM", "normMode": "layerNorm", "encoder_type": "cpc"}
    if with_predictor:
        expected |= {"rnnMode": "transformer", "multihead_rnn": True, "abspos": False}
    errors = [f"{key}={args[key]!r} (expected {value!r})" for key, value in expected.items() if args[key] != value]
    if args["cpc_mode"] not in (None, "none"):
        errors.append(f"cpc_mode={args['cpc_mode']!r} (expected None)")
    if args["hiddenEncoder"] != args["hiddenGar"]:
        errors.append(f"hiddenEncoder={args['hiddenEncoder']} != hiddenGar={args['hiddenGar']}")
    if errors:
        raise UnsupportedCPC3CheckpointError("Unsupported CPC3 architecture: " + ", ".join(errors))
    return {
        "hidden_size": args["hiddenEncoder"],
        "window_size": args["sizeWindow"],
        "num_predictions": args["nPredicts"],
        "num_lstm_layers": args["nLevelsGRU"],
        "predictor_output_dropout": 0.5 if bool(args["dropout"]) else 0.0,
    }


def _convert_model(model: Mapping[str, Tensor]) -> dict[str, Tensor]:
    state_dict = {}
    for key, value in _strip_module_prefix(model).items():
        if key.startswith("gEncoder.conv"):
            index, name = key.removeprefix("gEncoder.conv").split(".", 1)
            state_dict[f"encoder.{index}.conv.{name}"] = value
        elif key.startswith("gEncoder.batchNorm"):
            index, name = key.removeprefix("gEncoder.batchNorm").split(".", 1)
            state_dict[f"encoder.{index}.norm.{name}"] = value.reshape(-1)
        elif key.startswith("gAR.baseNet."):
            state_dict["auto_regressive." + key.removeprefix("gAR.baseNet.")] = value
        elif key not in _MODEL_DROPPED:
            msg = f"Unexpected key in CPC3 model: {key}"
            raise UnsupportedCPC3CheckpointError(msg)
    return state_dict


def _convert_predictor(criterion: Mapping[str, Tensor]) -> dict[str, Tensor]:
    prefix = "wPrediction.predictor.0."
    criterion = _strip_module_prefix(criterion)
    predictor = {key.removeprefix(prefix): value for key, value in criterion.items() if key.startswith(prefix)}
    if len(predictor) != len(criterion):
        others = sorted(key for key in criterion if not key.startswith(prefix))
        msg = f"Unexpected keys in CPC3 criterion (expected a single-layer multihead transformer): {others}"
        raise UnsupportedCPC3CheckpointError(msg)
    qkv = [predictor.pop(f"multihead.W{name}.weight") for name in "qkv"]
    state_dict = {"predictor.multihead.qkv.weight": torch.cat(qkv, dim=0)}
    for key, value in predictor.items():
        if key in _PREDICTOR_DROPPED:
            continue
        if key not in _PREDICTOR_RENAMES:
            msg = f"Unexpected key in CPC3 predictor: {key}"
            raise UnsupportedCPC3CheckpointError(msg)
        state_dict["predictor." + _PREDICTOR_RENAMES[key]] = value
    if "last_linear.weight" not in predictor and "last_linear.bias" not in predictor:  # Before CPC3 7866bb0
        norm = predictor["ln_ffnetwork.weight"]
        state_dict["predictor.last_linear.weight"] = torch.eye(norm.shape[0], dtype=norm.dtype)
        state_dict["predictor.last_linear.bias"] = torch.zeros_like(norm)
    return state_dict


def cpc3_to_state_dict(checkpoint: Mapping[str, Any]) -> dict[str, Tensor]:
    """Convert a loaded CPC3 checkpoint to a minicpc `CPC` state dict.

    The prediction network is converted only if the checkpoint has one ("cpcCriterion").
    """
    if not is_cpc3_checkpoint(checkpoint):
        msg = "Not a CPC3 checkpoint: no 'gEncoder' or 'weights' entry"
        raise UnsupportedCPC3CheckpointError(msg)
    state_dict = _convert_model(checkpoint["gEncoder"] if "gEncoder" in checkpoint else checkpoint["weights"])
    if "cpcCriterion" in checkpoint:
        state_dict |= _convert_predictor(checkpoint["cpcCriterion"])
    return state_dict
