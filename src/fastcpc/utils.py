from collections.abc import Iterable
from pathlib import Path

import torch


def previous_checkpoint(run_dir: Path) -> Path | None:
    ckpts = list(run_dir.glob("epoch_*/"))
    if not ckpts:
        return None
    return max(ckpts, key=lambda x: int(x.stem.removeprefix("epoch_")))


class NonFiniteError(Exception):
    """Non finite values were found."""


def params_norm(
    params: torch.Tensor | Iterable[torch.Tensor],
    norm_type: float = 2.0,
    *,
    error_if_nonfinite: bool = False,
) -> float:
    params = (params,) if isinstance(params, torch.Tensor) else tuple(params)
    total_norm = torch.linalg.norm(torch.stack(torch._foreach_norm(params, norm_type)), norm_type)
    if error_if_nonfinite and torch.logical_or(total_norm.isnan(), total_norm.isinf()):
        raise NonFiniteError
    return total_norm.item()


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float | torch.Tensor, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def log(self) -> float:
        avg = self.avg
        if isinstance(avg, torch.Tensor):
            avg = avg.item()
        self.reset()
        return avg


class Records:
    """Record average meters for multiple values."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.meters = {name: AverageMeter() for name in names}

    def __getitem__(self, name: str) -> AverageMeter:
        return self.meters[name]

    def log(self) -> dict[str, float]:
        return {name: meter.log() for name, meter in self.meters.items()}
