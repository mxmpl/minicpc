from collections.abc import Callable, Iterator
from itertools import chain
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

import numpy as np
import polars as pl
import torch
from more_itertools import chunked
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler
from torchcodec.decoders import AudioDecoder, WavDecoder

from .augmentation import SAMPLE_RATE, PitchReverbAugment

__all__ = [
    "AudioWindowDataset",
    "SameSpeakerBatchSampler",
    "SequentialBatchSampler",
    "build_dataloader",
    "load_audio",
    "num_samples",
    "read_manifest",
]

type Transform = Callable[[Tensor, torch.Generator], Tensor]
type WindowKey = tuple[int, int, int]  # (file index, offset in samples, augmentation seed)


class AudioFile(TypedDict):
    fileid: str
    path: str
    num_samples: int
    speaker: NotRequired[str]  # Needed for training (same-speaker batches) only


class InvalidAudioError(ValueError):
    pass


def _decoder(path: str | Path) -> AudioDecoder | WavDecoder:
    return WavDecoder(path) if Path(path).suffix.lower() == ".wav" else AudioDecoder(path)


def num_samples(path: str | Path) -> int:
    metadata = _decoder(path).metadata
    if metadata.duration_seconds_from_header is None or metadata.sample_rate is None:
        return _decoder(path).get_all_samples().data.shape[1]
    return round(metadata.duration_seconds_from_header * metadata.sample_rate)


def load_audio(path: str | Path, offset: int = 0, num_samples: int | None = None) -> Tensor:
    decoder = _decoder(path)
    if decoder.metadata.sample_rate != SAMPLE_RATE or decoder.metadata.num_channels != 1:
        raise InvalidAudioError(f"Expected mono {SAMPLE_RATE} Hz audio: {path}")
    stop = None if num_samples is None else (offset + num_samples) / SAMPLE_RATE
    waveform = decoder.get_samples_played_in_range(offset / SAMPLE_RATE, stop).data
    if num_samples is not None and waveform.shape[1] != num_samples:
        raise InvalidAudioError(f"Expected {num_samples} samples at offset {offset}, got {waveform.shape[1]}: {path}")
    return waveform


def read_manifest(manifest_path: str | Path) -> list[AudioFile]:
    path = Path(manifest_path)
    if path.suffix == ".csv":
        manifest = pl.read_csv(path, schema_overrides={"fileid": pl.Utf8, "speaker": pl.Utf8})
    elif path.suffix == ".jsonl":
        manifest = pl.read_ndjson(path)
    else:
        raise ValueError(f"Manifest must be a .csv or .jsonl file: {path}")
    if "num_frames" in manifest.columns:
        if "num_samples" in manifest.columns and not manifest["num_frames"].equals(manifest["num_samples"]):
            raise ValueError(f"Columns num_samples and num_frames disagree in {path}")
        manifest = manifest.drop("num_samples", strict=False).rename({"num_frames": "num_samples"})
    if missing := {"fileid", "path", "num_samples"} - set(manifest.columns):
        raise ValueError(f"Missing columns {sorted(missing)} in manifest {path}")
    if manifest["fileid"].n_unique() != len(manifest):
        raise ValueError(f"Duplicate file identifier in {path}")
    names = ["fileid", "path"] + (["speaker"] if "speaker" in manifest.columns else [])
    return manifest.select(pl.col(names).cast(pl.Utf8), pl.col("num_samples").cast(pl.Int64)).to_dicts()  # ty: ignore[invalid-explicit-return]


def window_offsets(num_samples: int, window_size: int, offset: int = 0) -> range:
    return range(offset, num_samples - window_size + 1, window_size)


class AudioWindowDataset(Dataset):
    def __init__(self, files: list[AudioFile], window_size: int, transform: Transform | None = None) -> None:
        super().__init__()
        self.files = files
        self.window_size = window_size
        self.transform = transform

    def __getitem__(self, key: WindowKey) -> tuple[Tensor, ...]:  # ty: ignore[lost-keyword-for-regular-parameter]
        file_index, offset, seed = key
        waveform = load_audio(self.files[file_index]["path"], offset, self.window_size)
        if self.transform is None:
            return (waveform,)
        return self.transform(waveform, torch.Generator().manual_seed(seed)), waveform


def local_batch_size(batch_size: int, world_size: int) -> int:
    if batch_size % world_size:
        raise ValueError(f"Batch size {batch_size} is not divisible by the number of processes {world_size}")
    return batch_size // world_size


class SameSpeakerBatchSampler(Sampler[list[WindowKey]]):
    def __init__(
        self,
        files: list[AudioFile],
        batch_size: int,
        window_size: int,
        seed: int,
        max_offset: int,
        *,
        group_size: int,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.files = files
        self.batch_size = batch_size
        self.window_size = window_size
        self.seed = seed
        self.max_offset = max_offset
        local_size = local_batch_size(batch_size, world_size)
        self.group_size = group_size
        if local_size % group_size:
            raise ValueError(f"Batch size per process {local_size} is not a multiple of the group size {group_size}")
        self.local_slice = slice(rank * local_size, (rank + 1) * local_size)
        if any("speaker" not in file for file in files):
            raise ValueError("Same-speaker batches need a speaker column in the training manifest")
        self.speaker_to_files: dict[str, list[int]] = {}
        for index, file in enumerate(files):
            self.speaker_to_files.setdefault(file["speaker"], []).append(index)
        self.set_epoch(0)

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        """Same global batches in every process: they only depend on (seed, epoch)."""
        self.start = start
        rng = np.random.default_rng((self.seed, epoch))
        offset = int(rng.integers(0, self.max_offset, endpoint=True))
        groups = []
        for file_indices in self.speaker_to_files.values():
            windows = [
                (index, start)
                for index in file_indices
                for start in window_offsets(self.files[index]["num_samples"], self.window_size, offset)
            ]
            rng.shuffle(windows)
            groups += [group for group in chunked(windows, self.group_size) if len(group) == self.group_size]
        rng.shuffle(groups)
        num_groups = self.batch_size // self.group_size
        batches = [list(chain(*batch)) for batch in chunked(groups, num_groups) if len(batch) == num_groups]
        seeds = rng.integers(0, 2**63, size=(len(batches), self.batch_size))
        local = self.local_slice
        self.batches = [
            [(index, start, int(seed)) for (index, start), seed in zip(batch[local], batch_seeds[local], strict=True)]  # ty: ignore[invalid-argument-type]
            for batch, batch_seeds in zip(batches, seeds, strict=True)
        ]

    @property
    def duration_in_seconds(self) -> float:
        return len(self) * self.batch_size * self.window_size / SAMPLE_RATE

    def __iter__(self) -> Iterator[list[WindowKey]]:
        return iter(self.batches[self.start :])

    def __len__(self) -> int:
        return len(self.batches)


class SequentialBatchSampler(Sampler[list[WindowKey]]):
    def __init__(
        self,
        files: list[AudioFile],
        batch_size: int,
        window_size: int,
        *,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        windows = [
            (index, start, 0)
            for index, file in enumerate(files)
            for start in window_offsets(file["num_samples"], window_size)
        ]
        num_batches = len(windows) // batch_size
        local_size = local_batch_size(batch_size, world_size)
        self.batches = [
            [windows[i + j * num_batches] for j in range(rank * local_size, (rank + 1) * local_size)]
            for i in range(num_batches)
        ]

    def __iter__(self) -> Iterator[list[WindowKey]]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def build_dataloader(
    manifest: str | Path,
    split: Literal["train", "validation"],
    *,
    window_size: int,
    batch_size: int,
    num_workers: int,
    group_size: int,
    seed: int = 0,
    max_offset: int = 0,
    augment_past: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    files = read_manifest(manifest)
    if split == "train":
        transform = PitchReverbAugment() if augment_past else None
        sampler = SameSpeakerBatchSampler(
            files, batch_size, window_size, seed, max_offset, group_size=group_size, rank=rank, world_size=world_size
        )
    elif split == "validation":
        transform = None
        sampler = SequentialBatchSampler(files, batch_size, window_size, rank=rank, world_size=world_size)
    else:
        raise ValueError(f"Unknown split {split!r}, expected 'train' or 'validation'")
    return DataLoader(
        AudioWindowDataset(files, window_size, transform),
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        generator=torch.Generator(),  # Do not draw worker seeds from the global RNG (used by dropout)
    )
