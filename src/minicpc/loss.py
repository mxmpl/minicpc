import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils._triton import has_triton

HAS_TRITON = has_triton()
if HAS_TRITON:
    from .kernels import negative_logits as triton_negative_logits

__all__ = ["InfoNCELoss"]


@torch.compiler.disable
def negative_indices(
    negative_samples: int,
    batch_size: int,
    seq_len: int,
    window_size: int,
    device: torch.device,
    generator: torch.Generator,
    group_size: int,
) -> Tensor:
    num_draws = negative_samples * window_size * batch_size
    batch_idx = torch.randint(0, group_size, (num_draws,), device=device, generator=generator)
    if group_size < batch_size:  # Offset of each sequence's group
        group_start = torch.arange(0, batch_size, group_size, device=device)
        batch_idx += group_start.repeat_interleave(group_size * negative_samples * window_size)
    seq_idx = torch.randint(1, seq_len, (num_draws,), device=device, generator=generator)
    base_idx = torch.arange(window_size, device=device).repeat(batch_size * negative_samples)
    seq_idx = torch.remainder(seq_idx + base_idx, seq_len)
    return seq_idx + batch_idx * seq_len


def negative_logits(predictions: Tensor, latent: Tensor, flat_idx: Tensor) -> Tensor:
    """(B, W, K, D) predictions, (B * T, D) latents, (B, W, N) row indices -> (B, W, K, N) logits."""
    if (
        HAS_TRITON
        and latent.is_cuda
        and predictions.dtype == latent.dtype == torch.float32
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return triton_negative_logits(
            predictions.contiguous(),
            latent.contiguous(),
            flat_idx.contiguous(),
            torch.backends.cuda.matmul.allow_tf32,
        )
    return predictions @ latent[flat_idx].transpose(2, 3)


class InfoNCELoss(nn.Module):
    def __init__(self, *, group_size: int, num_predicts: int = 12, negative_samples: int = 128) -> None:
        super().__init__()
        self.negative_samples = negative_samples
        self.num_predicts = num_predicts
        self.group_size = group_size

    def forward(self, predictions: Tensor, latent: Tensor, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        batch_size, seq_len, dim = latent.shape
        window_size = seq_len - self.num_predicts
        if batch_size % self.group_size:
            raise ValueError(f"Batch size {batch_size} is not a multiple of the group size {self.group_size}")
        flat_idx = negative_indices(
            self.negative_samples,
            batch_size,
            seq_len,
            window_size,
            latent.device,
            generator,
            self.group_size,
        )
        flat_idx = flat_idx.view(batch_size, self.negative_samples, window_size).transpose(1, 2)  # (B, W, N)
        positives = latent[:, 1:].unfold(1, self.num_predicts, 1).transpose(2, 3)  # (B, W, K, D)
        positive_logits = (predictions * positives).sum(dim=-1, keepdim=True)  # (B, W, K, 1)
        neg_logits = negative_logits(predictions, latent.reshape(-1, dim), flat_idx)  # (B, W, K, N)
        logits = torch.cat((positive_logits, neg_logits), dim=-1) / dim  # The positive is at index 0
        target = torch.zeros(logits.numel() // logits.size(-1), dtype=torch.long, device=latent.device)
        losses = F.cross_entropy(logits.flatten(0, 2), target, reduction="none").view(logits.shape[:-1])
        return losses.mean(dim=(0, 1)), self.accuracies(logits.detach(), flat_idx)

    def accuracies(self, logits: Tensor, flat_idx: Tensor) -> Tensor:
        batch_size, window_size, num_predicts, _ = logits.shape
        seq_len = window_size + num_predicts
        times = torch.arange(window_size, device=logits.device).unsqueeze(1)
        steps = times + torch.arange(1, num_predicts + 1, device=logits.device)  # (W, K): frame of each positive
        positive_idx = torch.arange(batch_size, device=logits.device).view(-1, 1, 1) * seq_len + steps  # (B, W, K)
        is_positive = flat_idx.unsqueeze(2) == positive_idx.unsqueeze(3)  # (B, W, K, N)
        best_negative = logits[..., 1:].masked_fill(is_positive, -torch.inf).amax(dim=-1)
        return (logits[..., 0] >= best_negative).float().mean(dim=(0, 1))
