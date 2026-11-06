from collections.abc import Callable, Iterator
from os import PathLike
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

import numpy as np
import polars as pl
import torch
from more_itertools import chunked
from torch import Tensor
from torch.utils.data import Dataset, Sampler
from torchcodec.decoders import AudioDecoder, WavDecoder
from torchdata.stateful_dataloader import StatefulDataLoader

from .augmentation import PitchReverbAugment

__all__ = [
    "AudioWindowDataset",
    "SameSpeakerBatchSampler",
    "SequentialBatchSampler",
    "build_dataloader",
    "load_audio",
    "num_samples",
    "read_manifest",
]

SAMPLE_RATE: int = 16_000

type Transform = Callable[[Tensor, torch.Generator], Tensor]
type WindowKey = tuple[int, int, int]  # (file index, offset in samples, augmentation seed)


class AudioFile(TypedDict):
    fileid: str
    path: str
    num_samples: int
    speaker: NotRequired[str]  # Needed for training (same-speaker batches) only


class InvalidAudioError(ValueError):
    pass


def _decoder(path: str | PathLike) -> AudioDecoder | WavDecoder:
    return WavDecoder(path) if Path(path).suffix.lower() == ".wav" else AudioDecoder(path)


def num_samples(path: str | PathLike) -> int:
    """Number of samples of an audio file, read from its header."""
    metadata = _decoder(path).metadata
    if metadata.duration_seconds_from_header is None:
        return _decoder(path).get_all_samples().data.shape[1]
    return round(metadata.duration_seconds_from_header * metadata.sample_rate)


def load_audio(path: str | PathLike, offset: int = 0, num_samples: int | None = None) -> Tensor:
    """Load `num_samples` samples (all if None) of a mono 16 kHz audio file, starting at sample `offset`."""
    decoder = _decoder(path)
    if decoder.metadata.sample_rate != SAMPLE_RATE or decoder.metadata.num_channels != 1:
        msg = f"Expected mono {SAMPLE_RATE} Hz audio: {path}"
        raise InvalidAudioError(msg)
    stop = None if num_samples is None else (offset + num_samples) / SAMPLE_RATE
    waveform = decoder.get_samples_played_in_range(offset / SAMPLE_RATE, stop).data
    if num_samples is not None and waveform.shape[1] != num_samples:
        msg = f"Expected {num_samples} samples at offset {offset}, got {waveform.shape[1]}: {path}"
        raise InvalidAudioError(msg)
    return waveform


def read_manifest(manifest_path: str | PathLike) -> list[AudioFile]:
    """Read a CSV or JSONL manifest (same format as SpidR) with columns fileid, path, num_samples and optionally
    speaker. `num_frames` is accepted as an alias of `num_samples`."""
    path = Path(manifest_path)
    if path.suffix == ".csv":
        manifest = pl.read_csv(path, schema_overrides={"fileid": pl.Utf8, "speaker": pl.Utf8})
    elif path.suffix == ".jsonl":
        manifest = pl.read_ndjson(path)
    else:
        msg = f"Manifest must be a .csv or .jsonl file: {path}"
        raise ValueError(msg)
    if "num_frames" in manifest.columns:
        if "num_samples" in manifest.columns and not manifest["num_frames"].equals(manifest["num_samples"]):
            msg = f"Columns num_samples and num_frames disagree in {path}"
            raise ValueError(msg)
        manifest = manifest.drop("num_samples", strict=False).rename({"num_frames": "num_samples"})
    if missing := {"fileid", "path", "num_samples"} - set(manifest.columns):
        msg = f"Missing columns {sorted(missing)} in manifest {path}"
        raise ValueError(msg)
    if manifest["fileid"].n_unique() != len(manifest):
        msg = f"Duplicate file identifier in {path}"
        raise ValueError(msg)
    names = ["fileid", "path"] + (["speaker"] if "speaker" in manifest.columns else [])
    return manifest.select(pl.col(names).cast(pl.Utf8), pl.col("num_samples").cast(pl.Int64)).to_dicts()


def window_offsets(num_samples: int, window_size: int, offset: int = 0) -> range:
    """Start of the non-overlapping windows fully inside a file, beginning at `offset`."""
    return range(offset, num_samples - window_size + 1, window_size)


class AudioWindowDataset(Dataset):
    """Windows of audio files, indexed by `WindowKey`. Return (past, future): past is augmented if a transform is
    given, future is always clean. The augmentation is seeded by the key, so it does not depend on the workers."""

    def __init__(self, files: list[AudioFile], window_size: int, transform: Transform | None = None) -> None:
        super().__init__()
        self.files = files
        self.window_size = window_size
        self.transform = transform

    def __getitem__(self, key: WindowKey) -> tuple[Tensor, Tensor]:
        file_index, offset, seed = key
        waveform = load_audio(self.files[file_index]["path"], offset, self.window_size)
        if self.transform is None:
            return waveform, waveform
        return self.transform(waveform, torch.Generator().manual_seed(seed)), waveform


class SameSpeakerBatchSampler(Sampler[list[WindowKey]]):
    """Batches of windows from the same speaker, as CPC3 `samespeaker` sampling, but windows never cross files.

    Each epoch: all windows are shifted by the same random offset in [0, max_offset] (as CPC3), shuffled within
    each speaker, cut into batches (incomplete ones are dropped), and batches are shuffled.
    Call `set_epoch` before iterating. Everything is a deterministic function of (seed, epoch).
    """

    def __init__(self, files: list[AudioFile], batch_size: int, window_size: int, seed: int, max_offset: int) -> None:
        self.files = files
        self.batch_size = batch_size
        self.window_size = window_size
        self.seed = seed
        self.max_offset = max_offset
        if any("speaker" not in file for file in files):
            msg = "Same-speaker batches need a speaker column in the training manifest"
            raise ValueError(msg)
        self.speaker_to_files: dict[str, list[int]] = {}
        for index, file in enumerate(files):
            self.speaker_to_files.setdefault(file["speaker"], []).append(index)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng((self.seed, epoch))
        offset = int(rng.integers(0, self.max_offset, endpoint=True))
        batches = []
        for file_indices in self.speaker_to_files.values():
            windows = [
                (index, start)
                for index in file_indices
                for start in window_offsets(self.files[index]["num_samples"], self.window_size, offset)
            ]
            rng.shuffle(windows)
            batches += [batch for batch in chunked(windows, self.batch_size) if len(batch) == self.batch_size]
        rng.shuffle(batches)
        seeds = rng.integers(0, 2**63, size=(len(batches), self.batch_size))
        self.batches = [
            [(index, start, int(seed)) for (index, start), seed in zip(batch, batch_seeds, strict=True)]
            for batch, batch_seeds in zip(batches, seeds, strict=True)
        ]

    @property
    def duration_in_seconds(self) -> float:
        return len(self) * self.batch_size * self.window_size / SAMPLE_RATE

    def __iter__(self) -> Iterator[list[WindowKey]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


class SequentialBatchSampler(Sampler[list[WindowKey]]):
    """Fixed batches for validation, as CPC3 `sequential` sampling: the windows (in manifest order) are split in
    `batch_size` contiguous parts, and batch i holds the i-th window of each part."""

    def __init__(self, files: list[AudioFile], batch_size: int, window_size: int) -> None:
        windows = [
            (index, start, 0)
            for index, file in enumerate(files)
            for start in window_offsets(file["num_samples"], window_size)
        ]
        num_batches = len(windows) // batch_size
        self.batches = [[windows[i + j * num_batches] for j in range(batch_size)] for i in range(num_batches)]

    def __iter__(self) -> Iterator[list[WindowKey]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def build_dataloader(
    manifest: str | PathLike,
    split: Literal["train", "validation"],
    *,
    window_size: int,
    batch_size: int,
    num_workers: int,
    seed: int = 0,
    max_offset: int = 0,
    augment_past: bool = False,
) -> StatefulDataLoader:
    files = read_manifest(manifest)
    if split == "train":
        transform = PitchReverbAugment() if augment_past else None
        sampler = SameSpeakerBatchSampler(files, batch_size, window_size, seed, max_offset)
    elif split == "validation":
        transform = None
        sampler = SequentialBatchSampler(files, batch_size, window_size)
    else:
        raise ValueError(f"Unknown split {split!r}, expected 'train' or 'validation'")
    return StatefulDataLoader(
        AudioWindowDataset(files, window_size, transform),
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        generator=torch.Generator(),  # Do not draw worker seeds from the global RNG (used by dropout)
    )
