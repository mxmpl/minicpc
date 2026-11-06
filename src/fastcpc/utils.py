import hashlib
import json
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from os import PathLike
from pathlib import Path
from typing import Any, BinaryIO
from urllib.error import HTTPError
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen

import orjson
import torch
from torch import Tensor
from torch.hub import load_state_dict_from_url
from tqdm import tqdm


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
        with urlopen(urljoin(str(path), name)) as response:  # noqa: S310 (http(s) only, checked by is_url)
            return json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise


def save_atomic(obj: Any, path: Path) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def write_jsonl(file: BinaryIO, infos: dict[str, Any]) -> None:
    file.write(orjson.dumps(infos, option=orjson.OPT_APPEND_NEWLINE))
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
        return {name: meter.pop() for name, meter in self.meters.items()}


def build_profiler(run_dir: Path, device: torch.device, start: int, num_steps: int = 5) -> torch.profiler.profile:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    def on_trace_ready(prof: torch.profiler.profile) -> None:
        out = run_dir / "profile"
        out.mkdir(parents=True, exist_ok=True)
        name = f"step_{prof.step_num}"
        prof.export_chrome_trace(str(out / f"{name}.json"))
        sort_by = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
        (out / f"{name}.txt").write_text(prof.key_averages().table(sort_by=sort_by, row_limit=50), encoding="utf-8")
        tqdm.write(f"Profile of {num_steps} steps written to {out / name}.{{json,txt}}")

    schedule = torch.profiler.schedule(skip_first=start, wait=0, warmup=1, active=num_steps, repeat=1)
    return torch.profiler.profile(
        activities=activities, schedule=schedule, on_trace_ready=on_trace_ready, record_shapes=True
    )
