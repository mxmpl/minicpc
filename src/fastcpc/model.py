import dataclasses
import json
import math
import warnings
from os import PathLike
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import CPCConfig
from .convert import CPC3_ARGS_FILE, cpc3_config, cpc3_to_state_dict, is_cpc3_checkpoint
from .registry import resolve_pretrained
from .utils import load_checkpoint, read_sibling_json

__all__ = ["CONFIG_FILE", "CPC"]

CONFIG_FILE = "config.json"


def relative_shift(x: Tensor) -> Tensor:
    """Transformer-XL relative shift: out[..., i, j] = x[..., i, L - 1 - (i - j)] for j <= i.
    Entries above the diagonal are garbage and must be masked."""
    *batch, length, _ = x.shape
    x = F.pad(x, (1, 0))  # (..., L, L + 1)
    return x.view(*batch, length + 1, length)[..., 1:, :]


class ChannelNorm(nn.Module):
    """Normalize each frame of a (B, C, T) input over channels, with unbiased variance."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.scale = math.sqrt((num_channels - 1) / num_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = x.transpose(1, 2)
        x = F.layer_norm(x, (self.num_channels,), self.weight * self.scale, self.bias, self.eps * self.scale**2)
        return x.transpose(1, 2)


class ConvLayerBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.norm = ChannelNorm(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.norm(self.conv(x)))


class MultiHeadAttention(nn.Module):
    def __init__(self, din: int, dout: int, num_heads: int, dropout: float, block_size: int) -> None:
        super().__init__()
        assert dout % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dout // num_heads
        self.dout = dout
        self.dropout = dropout
        self.block_size = block_size
        self.qkv = nn.Linear(din, dout * 3, bias=False)
        self.proj = nn.Linear(dout, dout, bias=False)
        self.relpos = nn.Parameter(torch.empty(self.head_dim, block_size))
        nn.init.uniform_(self.relpos, -1 / math.sqrt(self.head_dim), 1 / math.sqrt(self.head_dim))
        future = torch.ones(block_size, block_size, dtype=torch.bool).triu(diagonal=1)
        self.future_mask = nn.Buffer(future, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, seq_len, _ = x.shape
        assert seq_len <= self.block_size, f"Sequence length {seq_len} > block size {self.block_size}"
        q, k, v = self.qkv(x).split([self.dout, self.dout, self.dout], dim=-1)
        q, k, v = (t.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        bias = relative_shift(q @ self.relpos[:, self.block_size - seq_len :]) / math.sqrt(self.head_dim)
        bias = bias.masked_fill(self.future_mask[:seq_len, :seq_len], float("-inf"))
        dropout_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dropout_p)
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dout)
        return self.proj(y)


class Predictor(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_predicts: int,
        seq_len: int,
        dropout: float,
        fully_connected_dim: int,
        num_heads: int,
        prediction_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_predicts = num_predicts
        self.prediction_dropout = nn.Dropout(prediction_dropout)
        self.fully_connected = nn.Sequential(
            nn.Linear(hidden_size, fully_connected_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fully_connected_dim, hidden_size * num_predicts),
        )
        self.multihead = MultiHeadAttention(hidden_size, hidden_size, num_heads, dropout, seq_len)
        self.last_linear = nn.Linear(hidden_size, hidden_size)
        self.ln_multihead = nn.LayerNorm(hidden_size)
        self.ln_fully_connected = nn.LayerNorm(hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        y = self.ln_multihead(x + self.multihead(x))
        bsz, seqlen, _ = y.size()
        x = self.fully_connected(y).view(bsz, seqlen, self.num_predicts, self.hidden_size)
        y = y.view(bsz, seqlen, 1, self.hidden_size).expand(bsz, seqlen, self.num_predicts, self.hidden_size)
        return self.prediction_dropout(self.ln_fully_connected(self.last_linear(x + y)))


class GraphedLSTM:
    """Forward and backward of an LSTM captured in CUDA graphs, for inputs of one shape under one autocast state."""

    def __init__(self, lstm: nn.LSTM, shape: tuple[int, ...], dtype: torch.dtype | None, num_warmup: int = 3) -> None:
        self.lstm = lstm
        self.dtype = dtype
        self.params = tuple(lstm.parameters())
        self.static_input = torch.zeros(shape, device=self.params[0].device, requires_grad=True)
        stream = torch.cuda.Stream()  # Warmup (cuDNN workspaces, autotuning) outside the default stream, as capture
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(num_warmup):
                output = self.eager(self.static_input)
                torch.autograd.grad(output, (self.static_input, *self.params), torch.ones_like(output))
            del output  # Its autograd nodes belong to the warmup stream: the capture must not reuse them
        torch.cuda.current_stream().wait_stream(stream)
        self.forward_graph, self.backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward_graph, capture_error_mode="thread_local"):
            output = self.eager(self.static_input)
        self.static_grad_output = torch.empty_like(output)
        with torch.cuda.graph(self.backward_graph, pool=self.forward_graph.pool(), capture_error_mode="thread_local"):
            self.static_grads = torch.autograd.grad(output, (self.static_input, *self.params), self.static_grad_output)
        self.static_output = output.detach()  # Same memory, without the captured autograd graph

    def eager(self, x: Tensor) -> Tensor:
        with torch.autocast(x.device.type, self.dtype, enabled=self.dtype is not None, cache_enabled=False):
            return self.lstm(x)[0]

    def matches(self, x: Tensor) -> bool:
        device = x.device.type
        cast_dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None
        return x.shape == self.static_input.shape and x.dtype == self.static_input.dtype and cast_dtype == self.dtype

    def __call__(self, x: Tensor) -> Tensor:
        return _ReplayLSTM.apply(self, x, *self.params)


class _ReplayLSTM(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, graphed: GraphedLSTM, x: Tensor, *params: Tensor) -> Tensor:
        ctx.graphed = graphed
        graphed.static_input.copy_(x)
        graphed.forward_graph.replay()
        return graphed.static_output.clone()

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor | None, ...]:
        graphed = ctx.graphed
        graphed.static_grad_output.copy_(grad_outputs[0])
        graphed.backward_graph.replay()
        return (None, *(grad.clone() for grad in graphed.static_grads))


class CPC(nn.Module):
    def __init__(self, cfg: CPCConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = CPCConfig() if cfg is None else cfg
        self.window_size = cfg.window_size
        hidden_size = cfg.hidden_size
        self.encoder = nn.Sequential(
            ConvLayerBlock(1, hidden_size, 10, 5, 3),
            ConvLayerBlock(hidden_size, hidden_size, 8, 4, 2),
            ConvLayerBlock(hidden_size, hidden_size, 4, 2, 1),
            ConvLayerBlock(hidden_size, hidden_size, 4, 2, 1),
            ConvLayerBlock(hidden_size, hidden_size, 4, 2, 1),
        )
        self.auto_regressive = nn.LSTM(hidden_size, hidden_size, cfg.num_lstm_layers, batch_first=True)
        self.predictor = Predictor(
            hidden_size,
            cfg.num_predicts,
            cfg.window_size // self.downsampling_factor - cfg.num_predicts,
            cfg.dropout,
            cfg.fully_connected_dim,
            cfg.num_heads,
            cfg.prediction_dropout,
        )
        self._graphed_auto_regressive: GraphedLSTM | None = None  # Not a submodule: same state dict keys

    def graph_auto_regressive(self, batch_size: int, dtype: torch.dtype | None) -> None:
        self._graphed_auto_regressive = GraphedLSTM(
            self.auto_regressive,
            (batch_size, self.window_size // self.downsampling_factor, self.cfg.hidden_size),
            dtype,
        )

    def _auto_regressive(self, x: Tensor) -> Tensor:
        graphed = self._graphed_auto_regressive
        if graphed is not None and self.training and torch.is_grad_enabled() and graphed.matches(x):
            return graphed(x)
        return self.auto_regressive(x)[0]

    @property
    def downsampling_factor(self) -> int:
        return int(math.prod(block.conv.stride[0] for block in self.encoder))  # ty: ignore[not-subscriptable]

    def forward(self, past: Tensor, future: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if future is None:
            assert past.shape[2] == self.window_size
            latent_past = latent_future = self.encoder(past).permute(0, 2, 1)
        else:
            assert past.shape[2] == future.shape[2] == self.window_size
            latent = self.encoder(torch.cat((past, future), dim=0)).permute(0, 2, 1)
            latent_past, latent_future = torch.tensor_split(latent, 2, dim=0)
        contextual_past = self._auto_regressive(latent_past)
        predictions = self.predictor(contextual_past[:, : -self.predictor.num_predicts])
        return predictions, latent_future

    def extract_features(self, x: Tensor) -> list[Tensor]:
        """Output of the convolutional encoder, then of each LSTM layer from the first to the last.

        Returns `1 + num_lstm_layers` tensors, each of shape (B, T, hidden_size).
        """
        lstm = self.auto_regressive
        x = self.encoder(x).permute(0, 2, 1)
        zeros = x.new_zeros(1, x.shape[0], lstm.hidden_size)
        outputs = [x]
        for weights in lstm.all_weights:  # [w_ih, w_hh, b_ih, b_hh] of each layer
            flat = torch.cat([w.flatten() for w in weights]).split([w.numel() for w in weights])
            weights = [f.view_as(w) for f, w in zip(flat, weights, strict=True)]
            x, _, _ = torch.lstm(x, (zeros, zeros), weights, lstm.bias, 1, 0.0, False, False, lstm.batch_first)
            outputs.append(x)
        return outputs

    @classmethod
    def from_pretrained(
        cls,
        path: str | PathLike,
        *,
        cpc3_args: str | PathLike | None = None,
        **overrides: Any,
    ) -> "CPC":
        """Load a fastcpc checkpoint or a CPC3 checkpoint (converted), from a local path, a URL, or the name of a
        registered pretrained model (see `fastcpc.PRETRAINED`, or run `python -m fastcpc list`).

        fastcpc: weights (`epoch_{n}.pt`), a training checkpoint (`checkpoint.pt`) or a bare state dict.
        The architecture is read from the `config.json` next to the checkpoint (a full training configuration
        with a "model" entry, or a bare `CPCConfig`), and defaults to `CPCConfig()` if there is none.
        CPC3: the architecture is read from `cpc3_args` if given, else from the checkpoint itself (older layout),
        else from `checkpoint_args.json` next to the checkpoint. CPC3 checkpoints without a prediction network
        keep a randomly initialized predictor.
        In both cases, `overrides` replace fields of the model configuration.
        The model is returned in eval mode (no dropout): call `.train()` to train it further.
        """
        path = resolve_pretrained(path)
        checkpoint = load_checkpoint(path)
        if not is_cpc3_checkpoint(checkpoint):
            if (data := read_sibling_json(path, CONFIG_FILE)) is not None:
                cfg = CPCConfig.from_dict(data)
            else:
                warnings.warn(f"No {CONFIG_FILE} next to {path}: using the default model config", stacklevel=2)
                cfg = CPCConfig()
            model = cls(dataclasses.replace(cfg, **overrides))
            model.load_state_dict(checkpoint.get("model", checkpoint))
            return model.eval()
        if cpc3_args is not None:
            args = json.loads(Path(cpc3_args).read_text(encoding="utf-8"))
        elif "config" in checkpoint:
            args = dict(checkpoint["config"])
        elif (args := read_sibling_json(path, CPC3_ARGS_FILE)) is None:
            msg = f"CPC3 checkpoint without {CPC3_ARGS_FILE} next to it: {path}. Pass `cpc3_args`."
            raise FileNotFoundError(msg)
        with_predictor = "cpcCriterion" in checkpoint
        cfg = CPCConfig(**cpc3_config(args, with_predictor=with_predictor) | overrides)
        model = cls(cfg)
        missing, unexpected = model.load_state_dict(cpc3_to_state_dict(checkpoint), strict=False)
        if unexpected or (with_predictor and missing) or any(not key.startswith("predictor.") for key in missing):
            msg = f"Error loading converted CPC3 checkpoint. Missing keys: {missing}. Unexpected keys: {unexpected}"
            raise RuntimeError(msg)
        if not with_predictor:
            warnings.warn("CPC3 checkpoint has no prediction network: predictor is randomly initialized", stacklevel=2)
        return model.eval()
