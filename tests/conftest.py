import functools
import http.server
import os
import sys
import threading
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import HealthCheck, settings
from torchcodec.encoders import AudioEncoder

from minicpc.config import CPCConfig
from minicpc.data import SAMPLE_RATE

CPC3_ROOT = Path(__file__).parent / "CPC3"
if not (CPC3_ROOT / "cpc").is_dir():
    raise RuntimeError("CPC3 submodule missing: run `git submodule update --init`")
# `cpc.criterion` imports progressbar (only used for supervised alignment, not by the code tested here)
sys.modules.setdefault("progressbar", types.ModuleType("progressbar"))

settings.register_profile(
    "default", deadline=None, max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
settings.register_profile("ci", parent=settings.get_profile("default"), max_examples=100)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

# Small architecture: 3200 samples = 20 frames, predictor input of 20 - 4 = 16 frames
TINY = CPCConfig(hidden_size=32, window_size=3200, num_predictions=4, num_lstm_layers=2, predictor_ffn_dim=64)

type WriteAudio = Callable[..., tuple[Path, torch.Tensor]]


@pytest.fixture
def tiny_config() -> CPCConfig:
    return TINY


def random_pcm16(num_samples: int, *, num_channels: int = 1, seed: int = 0) -> torch.Tensor:
    """Random audio exactly representable in 16-bit PCM, so that WAV / FLAC round trips are lossless."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(-(2**15), 2**15, (num_channels, num_samples), generator=generator) / 2**15


@pytest.fixture
def write_audio(tmp_path: Path) -> WriteAudio:
    """Write random 16-bit audio to `tmp_path / name` and return the path and the samples."""

    def write(
        name: str, num_samples: int, *, sample_rate: int = SAMPLE_RATE, num_channels: int = 1, seed: int = 0
    ) -> tuple[Path, torch.Tensor]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        samples = random_pcm16(num_samples, num_channels=num_channels, seed=seed)
        AudioEncoder(samples, sample_rate=sample_rate).to_file(path)
        return path, samples

    return write


@pytest.fixture
def single_thread() -> Iterator[None]:
    """Multi-threaded CPU kernels are not bitwise deterministic."""
    num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(num_threads)


type MakeCorpus = Callable[..., Path]


@pytest.fixture
def make_corpus(tmp_path: Path, write_audio: WriteAudio) -> MakeCorpus:
    """Write WAV files and a CSV manifest. `durations` maps each speaker to the lengths (in samples) of its files."""

    def make(durations: dict[str, list[int]], *, name: str = "manifest.csv", suffix: str = ".wav") -> Path:
        rows = ["fileid,path,num_samples,speaker"]
        seed = 0
        for speaker, lengths in durations.items():
            for i, length in enumerate(lengths):
                fileid = f"{speaker}-{i}"
                path, _ = write_audio(f"audio/{speaker}/{fileid}{suffix}", length, seed=seed)
                rows.append(f"{fileid},{path},{length},{speaker}")
                seed += 1
        manifest = tmp_path / name
        manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return manifest

    return make


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # ruff: ignore[builtin-parameter-shadowing]
        pass


@pytest.fixture
def http_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, Path]]:
    """Serve `tmp_path / "www"` over HTTP; the torch hub cache is redirected to `tmp_path / "hub"`."""
    root = tmp_path / "www"
    root.mkdir()
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "hub"))
    handler = functools.partial(QuietHandler, directory=root)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{server.server_address[1]}", root
        server.shutdown()
