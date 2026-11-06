import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = ["InfoNCELoss"]


@torch.compiler.disable
def negative_indices(
    negative_samples: int,
    batch_size: int,
    seq_len: int,
    window_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> Tensor:
    num_draws = negative_samples * window_size * batch_size
    batch_idx = torch.randint(0, batch_size, (num_draws,), device=device, generator=generator)
    seq_idx = torch.randint(1, seq_len, (num_draws,), device=device, generator=generator)
    base_idx = torch.arange(window_size, device=device).repeat(batch_size * negative_samples)
    seq_idx = torch.remainder(seq_idx + base_idx, seq_len)
    return seq_idx + batch_idx * seq_len


class InfoNCELoss(nn.Module):
    def __init__(self, *, num_predicts: int = 12, negative_samples: int = 128) -> None:
        super().__init__()
        self.negative_samples = negative_samples
        self.num_predicts = num_predicts

    def forward(self, predictions: Tensor, latent: Tensor, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        batch_size, seq_len, dim = latent.shape
        window_size = seq_len - self.num_predicts
        flat_idx = negative_indices(self.negative_samples, batch_size, seq_len, window_size, latent.device, generator)
        negatives = latent.reshape(-1, dim)[flat_idx].view(batch_size, self.negative_samples, window_size, dim)
        target = torch.zeros(batch_size * window_size, dtype=torch.long, device=latent.device)
        losses, accuracies = [], []
        for k in range(self.num_predicts):
            positives = latent[:, k + 1 : k + 1 + window_size].unsqueeze(1)
            candidates = torch.cat((positives, negatives), dim=1)  # The positive is at index 0
            logits = (predictions[:, :, k].unsqueeze(1) * candidates).mean(dim=3)
            logits = logits.permute(0, 2, 1).reshape(-1, logits.size(1))
            losses.append(F.cross_entropy(logits, target))
            accuracies.append((logits.argmax(dim=1) == target).float().mean())
        return torch.stack(losses), torch.stack(accuracies)
