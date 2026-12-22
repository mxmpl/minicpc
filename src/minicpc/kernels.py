"""Triton kernels for the negative logits of the InfoNCE loss (CUDA, float32).

`negative_logits(predictions, latent, indices, tf32)[b, w, k, n] = predictions[b, w, k] · latent[indices[b, w, n]]`,
computed without materializing the (B, W, N, D) negatives. In PyTorch, the gather and its backward (a scatter-add
of the (B, W, N, D) gradient into the latents) took ~75% of the loss time. Here each program gathers its rows from
the latents, which stay in L2, and the backward adds its contributions to the latent gradient with atomic adds
(non-deterministic summation order, like the scatter-add of `index_put` on CUDA).
"""

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

__all__ = ["negative_logits"]


@triton.jit
def _forward_kernel(
    pred_ptr,  # (BW, K, D)
    latent_ptr,  # (rows, D)
    idx_ptr,  # (BW, N)
    out_ptr,  # (BW, K, N)
    K,
    N,
    D,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PRECISION: tl.constexpr,
) -> None:
    bw = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_k, mask_n = offs_k < K, offs_n < N
    rows = tl.load(idx_ptr + bw * N + offs_n, mask=mask_n, other=0)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)  # Transposed: faster than (BLOCK_K, BLOCK_N) in ieee
    for d0 in range(0, D, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        pred = tl.load(
            pred_ptr + (bw * K + offs_k[:, None]) * D + offs_d[None, :],
            mask=mask_k[:, None] & mask_d[None, :],
            other=0.0,
        )
        negatives = tl.load(
            latent_ptr + rows[:, None] * D + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0.0
        )
        acc += tl.dot(negatives, tl.trans(pred), input_precision=PRECISION)
    tl.store(out_ptr + (bw * K + offs_k[None, :]) * N + offs_n[:, None], acc, mask=mask_k[None, :] & mask_n[:, None])


@triton.jit
def _backward_kernel(
    grad_ptr,  # (BW, K, N)
    pred_ptr,  # (BW, K, D)
    latent_ptr,  # (rows, D)
    idx_ptr,  # (BW, N)
    grad_pred_ptr,  # (BW, K, D)
    grad_latent_ptr,  # (rows, D), zero-initialized
    K,
    N,
    D,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PRECISION: tl.constexpr,
) -> None:
    bw = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_k, mask_d = offs_k < K, offs_d < D
    pred_offsets = (bw * K + offs_k[:, None]) * D + offs_d[None, :]
    pred = tl.load(pred_ptr + pred_offsets, mask=mask_k[:, None] & mask_d[None, :], other=0.0)
    grad_pred = tl.zeros((BLOCK_K, BLOCK_D), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        rows = tl.load(idx_ptr + bw * N + offs_n, mask=mask_n, other=0)
        grad = tl.load(
            grad_ptr + (bw * K + offs_k[:, None]) * N + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        latent_offsets = rows[:, None] * D + offs_d[None, :]
        mask_tile = mask_n[:, None] & mask_d[None, :]
        negatives = tl.load(latent_ptr + latent_offsets, mask=mask_tile, other=0.0)
        grad_pred += tl.dot(grad, negatives, input_precision=PRECISION)
        grad_negatives = tl.dot(tl.trans(grad), pred, input_precision=PRECISION)
        tl.atomic_add(grad_latent_ptr + latent_offsets, grad_negatives, mask=mask_tile, sem="relaxed")
    tl.store(grad_pred_ptr + pred_offsets, grad_pred, mask=mask_k[:, None] & mask_d[None, :])


def _block_k(num_predictions: int) -> int:
    return max(16, triton.next_power_of_2(num_predictions))  # tl.dot needs dimensions >= 16


@triton_op("minicpc::negative_logits", mutates_args=())
def negative_logits(predictions: Tensor, latent: Tensor, indices: Tensor, tf32: bool) -> Tensor:
    """(B, W, K, D) predictions, (rows, D) latents, (B, W, N) row indices -> (B, W, K, N) float32 logits.
    All contiguous, predictions and latent in float32. `tf32`: TF32 tensor cores instead of exact float32."""
    *batch, num_predictions, dim = predictions.shape
    num_negatives = indices.size(-1)
    out = predictions.new_empty((*batch, num_predictions, num_negatives))
    block_n, block_d = 128, 32
    grid = (indices.numel() // num_negatives, triton.cdiv(num_negatives, block_n))
    wrap_triton(_forward_kernel)[grid](
        predictions,
        latent,
        indices,
        out,
        num_predictions,
        num_negatives,
        dim,
        BLOCK_K=_block_k(num_predictions),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        PRECISION="tf32" if tf32 else "ieee",
        num_warps=4 if tf32 else 2,
    )
    return out


@triton_op("minicpc::negative_logits_backward", mutates_args=())
def _negative_logits_backward(
    grad: Tensor, predictions: Tensor, latent: Tensor, indices: Tensor, tf32: bool
) -> tuple[Tensor, Tensor]:
    *_, num_predictions, dim = predictions.shape
    num_negatives = indices.size(-1)
    grad_predictions, grad_latent = torch.empty_like(predictions), torch.zeros_like(latent)
    block_n, block_d = 32, 64
    grid = (indices.numel() // num_negatives, triton.cdiv(dim, block_d))
    wrap_triton(_backward_kernel)[grid](
        grad,
        predictions,
        latent,
        indices,
        grad_predictions,
        grad_latent,
        num_predictions,
        num_negatives,
        dim,
        BLOCK_K=_block_k(num_predictions),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        PRECISION="tf32" if tf32 else "ieee",
        num_warps=2,
    )
    return grad_predictions, grad_latent


def _setup_context(ctx: torch.autograd.function.FunctionCtx, inputs: tuple, output: Tensor) -> None:  # ruff: ignore[unused-function-parameter]
    predictions, latent, indices, tf32 = inputs
    ctx.save_for_backward(predictions, latent, indices)
    ctx.tf32 = tf32  # ty: ignore[missing-attribute]


def _backward(ctx: torch.autograd.function.FunctionCtx, grad: Tensor) -> tuple[Tensor, Tensor, None, None]:
    predictions, latent, indices = ctx.saved_tensors  # ty: ignore[missing-attribute]
    grad_predictions, grad_latent = _negative_logits_backward(
        grad.contiguous(),
        predictions,
        latent,
        indices,
        ctx.tf32,  # ty: ignore[missing-attribute]
    )
    return grad_predictions, grad_latent, None, None


negative_logits.register_autograd(_backward, setup_context=_setup_context)
