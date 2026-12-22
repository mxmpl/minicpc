import dataclasses
import hashlib
import json
import math
import os
import subprocess
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from functools import cached_property
from os import PathLike
from pathlib import Path
from typing import Any, BinaryIO
from urllib.error import HTTPError
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen

import torch
from torch import Tensor
from torch import distributed as dist
from torch.hub import load_state_dict_from_url


def is_url(path: str | PathLike) -> bool:
    return urlparse(str(path)).scheme in {"http", "https"}


def load_checkpoint(path: str | PathLike) -> dict[str, Any]:
    if not is_url(path):
        return torch.load(path, map_location="cpu", weights_only=True)
    url = str(path)
    file_name = f"{hashlib.sha256(url.encode()).hexdigest()[:16]}-{Path(urlparse(url).path).name}"
    return load_state_dict_from_url(url, map_location="cpu", weights_only=True, file_name=file_name)


def read_sibling_json(path: str | PathLike, name: str) -> dict[str, Any] | None:
    if not is_url(path):
        sibling = Path(path).parent / name
        return json.loads(sibling.read_text(encoding="utf-8")) if sibling.is_file() else None
    try:
        with urlopen(urljoin(str(path), name)) as response:  # ruff: ignore[suspicious-url-open-usage]
            return json.load(response)
    except HTTPError as error:
        if error.code == 404:
            error.close()
            return None
        raise


def save_atomic(obj: Any, path: Path) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def write_jsonl(file: BinaryIO, infos: dict[str, Any]) -> None:
    infos = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in infos.items()}
    line = json.dumps(infos, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    file.write(f"{line}\n".encode())
    file.flush()


def autocast_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]


def autocast(device: torch.device, dtype: torch.dtype | None) -> AbstractContextManager:
    return nullcontext() if dtype is None else torch.autocast(device.type, dtype=dtype)


def to_device(batch: Iterable[Tensor], device: torch.device) -> list[Tensor]:
    """(past, future), or (window,) without augmentation: the model then encodes it once."""
    return [x.to(device, non_blocking=True) for x in batch]


class AverageMeter:
    """Compute and store the average and current value."""

    def __init__(self, device: torch.device, dtype: torch.dtype = torch.float32) -> None:
        self.device = device
        self.dtype = dtype
        self.reset()

    def reset(self) -> None:
        self.sum = torch.zeros((), device=self.device, dtype=self.dtype)
        self.count = torch.zeros((), device=self.device, dtype=torch.long)

    def update(self, val: torch.Tensor, n: int | torch.Tensor = 1) -> None:
        self.sum += val * n
        self.count += n

    def pop(self) -> float:
        avg = self.sum / self.count
        self.reset()
        return avg.item()


class AverageMeters:
    """Record average meters for multiple values."""

    def __init__(self, names: list[str], device: torch.device, *, dtype: torch.dtype = torch.float32) -> None:
        self.names = names
        self.device = device
        self.dtype = dtype
        self.meters = {name: AverageMeter(device, dtype) for name in names}

    def __getitem__(self, name: str) -> AverageMeter:
        return self.meters[name]

    def reset(self) -> None:
        for meter in self.meters.values():
            meter.reset()

    def update(self, **kwargs: torch.Tensor) -> None:
        for name, value in kwargs.items():
            if name not in self.meters:
                self.meters[name] = AverageMeter(self.device, self.dtype)
            self.meters[name].update(value)

    def pop(self) -> dict[str, float]:
        totals = torch.stack([torch.stack((m.sum.double(), m.count.double())) for m in self.meters.values()])
        if dist.is_initialized():
            dist.all_reduce(totals)
        self.reset()
        return dict(zip(self.meters, (totals[:, 0] / totals[:, 1]).tolist(), strict=True))


def build_profiler(run_dir: Path, device: torch.device, start: int, num_steps: int = 5) -> torch.profiler.profile:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    def on_trace_ready(prof: torch.profiler.profile) -> None:
        out = run_dir / "profile"
        out.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(out / f"step_{prof.step_num}.json"))

    return torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(skip_first=start, wait=0, warmup=1, active=num_steps, repeat=1),
        on_trace_ready=on_trace_ready,
        record_shapes=True,
    )


@dataclasses.dataclass(frozen=True)
class DistributedEnvironment:
    rank: int
    local_rank: int
    world_size: int

    @cached_property
    def is_main(self) -> bool:
        return self.rank == 0


def distributed_environment() -> DistributedEnvironment:
    if "LOCAL_RANK" in os.environ:  # torchrun
        return DistributedEnvironment(
            int(os.environ["RANK"]),
            int(os.environ["LOCAL_RANK"]),
            int(os.environ["WORLD_SIZE"]),
        )
    if int(os.getenv("SLURM_NTASKS", "1")) > 1:
        command = ["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]]
        master_addr = subprocess.run(command, capture_output=True, check=True, text=True).stdout.split()[0]  # ruff: ignore[subprocess-without-shell-equals-true]
        os.environ.setdefault("MASTER_ADDR", master_addr)
        os.environ.setdefault("MASTER_PORT", str(20_000 + int(os.environ["SLURM_JOB_ID"]) % 10_000))
        return DistributedEnvironment(
            int(os.environ["SLURM_PROCID"]),
            int(os.environ["SLURM_LOCALID"]),
            int(os.environ["SLURM_NTASKS"]),
        )
    return DistributedEnvironment(0, 0, 1)
