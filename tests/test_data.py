import functools
import itertools
import json
from itertools import chain
from pathlib import Path

import pytest
import torch
from conftest import MakeCorpus, WriteAudio
from hypothesis import given
from hypothesis import strategies as st

from minicpc.data import (
    AudioFile,
    AudioWindowDataset,
    InvalidAudioError,
    SameSpeakerBatchSampler,
    SequentialBatchSampler,
    build_dataloader,
    load_audio,
    num_samples,
    read_manifest,
    window_offsets,
)

# Audio decoding


@pytest.mark.parametrize("suffix", [".wav", ".flac"])
def test_num_samples(write_audio: WriteAudio, suffix: str) -> None:
    path, samples = write_audio(f"a{suffix}", 12345)
    assert num_samples(path) == samples.shape[1] == 12345


@pytest.mark.parametrize("suffix", [".wav", ".WAV", ".flac"])
def test_load_audio_full(write_audio: WriteAudio, suffix: str) -> None:
    path, samples = write_audio(f"a{suffix}", 8000)
    assert torch.equal(load_audio(path), samples)
    assert torch.equal(load_audio(str(path)), samples)


FLAC_FRAME = 1152  # Frame size of the FLAC files written by torchcodec


@pytest.mark.parametrize("suffix", [".wav", ".flac"])
@given(data=st.data())
def test_load_audio_windows_are_sample_exact(write_audio: WriteAudio, suffix: str, data: st.DataObject) -> None:
    length = 9001
    path, samples = write_audio(f"a{suffix}", length)
    # FLAC: seeking into the third-to-last frame fails (see test_load_audio_flac_seek_near_the_end)
    max_offset = length - 1 if suffix == ".wav" else (length // FLAC_FRAME - 2) * FLAC_FRAME
    offset = data.draw(st.integers(0, max_offset), label="offset")
    size = data.draw(st.integers(1, length - offset), label="size")
    window = load_audio(path, offset, size)
    assert torch.equal(window, samples[:, offset : offset + size])
    assert torch.equal(load_audio(path, offset), samples[:, offset:])


@pytest.mark.xfail(raises=RuntimeError, strict=True, reason="torchcodec / FFmpeg FLAC seeking bug")
def test_load_audio_flac_seek_near_the_end(write_audio: WriteAudio) -> None:
    """Seeking to a sample inside the third-to-last frame of a FLAC file without seek table fails.

    Training windows are not affected: they start at least `window_size` samples before the end, and
    `window_size` (20480) is much larger than 3 FLAC frames (1152 samples here, 4096 for LibriSpeech).
    """
    length = 9001  # Frames start at 0, 1152, ..., 8064: the third-to-last one is [5760, 6912)
    path, samples = write_audio("a.flac", length)
    assert torch.equal(load_audio(path, 6000, 1), samples[:, 6000:6001])


def test_load_audio_past_the_end(write_audio: WriteAudio) -> None:
    path, _ = write_audio("a.wav", 1000)
    with pytest.raises(InvalidAudioError, match="Expected 200 samples at offset 900"):
        load_audio(path, 900, 200)


@pytest.mark.parametrize(("sample_rate", "num_channels"), [(8000, 1), (16000, 2)])
def test_load_audio_invalid_format(write_audio: WriteAudio, sample_rate: int, num_channels: int) -> None:
    path, _ = write_audio("a.wav", 1000, sample_rate=sample_rate, num_channels=num_channels)
    with pytest.raises(InvalidAudioError, match="mono 16000 Hz"):
        load_audio(path)


# Manifests

ROWS = [
    {"fileid": "001", "path": "/a/1.wav", "num_samples": 100, "speaker": "007"},
    {"fileid": "2", "path": "/a/2.flac", "num_samples": 200, "speaker": "8"},
]


def write_csv(path: Path, header: str, lines: list[str]) -> Path:
    path.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    return path


def test_read_manifest_csv(tmp_path: Path) -> None:
    lines = [",".join(str(row[key]) for key in ("fileid", "path", "num_samples", "speaker")) for row in ROWS]
    manifest = read_manifest(write_csv(tmp_path / "m.csv", "fileid,path,num_samples,speaker", lines))
    assert manifest == ROWS  # Identifiers and speakers stay strings (leading zeros kept)


def test_read_manifest_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in ROWS), encoding="utf-8")
    assert read_manifest(path) == ROWS


def test_read_manifest_jsonl_numeric_ids(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    path.write_text('{"fileid": 1, "path": "/a.wav", "num_samples": 3, "speaker": 5}\n', encoding="utf-8")
    assert read_manifest(path) == [{"fileid": "1", "path": "/a.wav", "num_samples": 3, "speaker": "5"}]


def test_read_manifest_without_speaker(tmp_path: Path) -> None:
    manifest = read_manifest(write_csv(tmp_path / "m.csv", "path,fileid,num_samples", ["/a.wav,a,10"]))
    assert manifest == [{"fileid": "a", "path": "/a.wav", "num_samples": 10}]


def test_read_manifest_num_frames_alias(tmp_path: Path) -> None:
    manifest = read_manifest(write_csv(tmp_path / "m.csv", "fileid,path,num_frames", ["a,/a.wav,10"]))
    assert manifest == [{"fileid": "a", "path": "/a.wav", "num_samples": 10}]
    both = write_csv(tmp_path / "both.csv", "fileid,path,num_frames,num_samples", ["a,/a.wav,10,10"])
    assert read_manifest(both) == manifest
    mismatch = write_csv(tmp_path / "bad.csv", "fileid,path,num_frames,num_samples", ["a,/a.wav,10,11"])
    with pytest.raises(ValueError, match="disagree"):
        read_manifest(mismatch)


def test_read_manifest_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.csv or \.jsonl"):
        read_manifest(tmp_path / "m.tsv")
    with pytest.raises(ValueError, match=r"Missing columns \['num_samples'\]"):
        read_manifest(write_csv(tmp_path / "missing.csv", "fileid,path", ["a,/a.wav"]))
    with pytest.raises(ValueError, match="Duplicate"):
        read_manifest(write_csv(tmp_path / "dup.csv", "fileid,path,num_samples", ["a,/a.wav,1", "a,/b.wav,2"]))


# Windows and samplers


@given(num_samples=st.integers(0, 10_000), window_size=st.integers(1, 2000), data=st.data())
def test_window_offsets(num_samples: int, window_size: int, data: st.DataObject) -> None:
    offset = data.draw(st.integers(0, window_size), label="offset")
    starts = list(window_offsets(num_samples, window_size, offset))
    assert len(starts) == max(0, (num_samples - offset) // window_size)
    assert all(start + window_size <= num_samples for start in starts)
    assert all(b - a == window_size for a, b in itertools.pairwise(starts))
    assert not starts or starts[0] == offset


def files_strategy() -> st.SearchStrategy[list[AudioFile]]:
    file = st.fixed_dictionaries({"num_samples": st.integers(0, 5000), "speaker": st.sampled_from("abcd")})
    return st.lists(file, min_size=1, max_size=12).map(
        lambda files: [
            AudioFile(fileid=str(i), path=f"/{i}.wav", num_samples=f["num_samples"], speaker=f["speaker"])
            for i, f in enumerate(files)
        ]
    )


@given(
    files=files_strategy(),
    batch_size=st.integers(1, 5),
    window_size=st.integers(50, 500),
    seed=st.integers(0, 2**32 - 1),
    epoch=st.integers(0, 1000),
    random_offset=st.booleans(),
)
def test_same_speaker_batches(
    files: list[AudioFile], batch_size: int, window_size: int, seed: int, epoch: int, random_offset: bool
) -> None:
    max_offset = window_size // 2 if random_offset else 0
    sampler = SameSpeakerBatchSampler(files, batch_size, window_size, seed, max_offset, group_size=batch_size)
    sampler.set_epoch(epoch)
    batches = list(sampler)
    assert len(batches) == len(sampler)
    assert sampler.duration_in_seconds == len(sampler) * batch_size * window_size / 16000
    keys = [key for batch in batches for key in batch]
    assert len({(index, start) for index, start, _ in keys}) == len(keys)  # No window twice
    offsets = {start % window_size for _, start, _ in keys}
    assert len(offsets) <= 1  # Same offset for all windows of an epoch
    assert all(offset <= max_offset for offset in offsets)
    for batch in batches:
        assert len(batch) == batch_size  # Partial batches are dropped
        assert len({files[index]["speaker"] for index, _, _ in batch}) == 1
        assert all(0 <= start and start + window_size <= files[index]["num_samples"] for index, start, _ in batch)
    # Per speaker, all windows but those of the dropped partial batch are used
    for speaker in {file["speaker"] for file in files}:
        offset = next(iter(offsets)) if offsets else None
        if offset is None:
            continue
        available = sum(
            len(window_offsets(file["num_samples"], window_size, offset))
            for file in files
            if file["speaker"] == speaker
        )
        used = sum(1 for index, _, _ in keys if files[index]["speaker"] == speaker)
        assert used == available - available % batch_size


@given(files=files_strategy(), seed=st.integers(0, 2**32 - 1), epoch=st.integers(0, 1000))
def test_same_speaker_batches_are_deterministic(files: list[AudioFile], seed: int, epoch: int) -> None:
    a = SameSpeakerBatchSampler(files, 2, 100, seed, 50, group_size=2)
    b = SameSpeakerBatchSampler(files, 2, 100, seed, 50, group_size=2)
    b.set_epoch(epoch + 1)
    b.set_epoch(epoch)  # Depends on (seed, epoch) only, not on the history
    a.set_epoch(epoch)
    assert list(a) == list(b)


def test_same_speaker_batches_change_with_epoch_and_seed() -> None:
    files = [AudioFile(fileid=str(i), path="", num_samples=100_000, speaker=str(i % 3)) for i in range(6)]
    sampler = SameSpeakerBatchSampler(files, 4, 1000, seed=0, max_offset=500, group_size=4)
    epoch_0 = list(sampler)
    sampler.set_epoch(1)
    assert list(sampler) != epoch_0
    assert list(SameSpeakerBatchSampler(files, 4, 1000, seed=1, max_offset=500, group_size=4)) != epoch_0
    seeds = [seed for batch in epoch_0 for _, _, seed in batch]
    assert len(set(seeds)) == len(seeds)  # Each window has its own augmentation seed


def test_same_speaker_requires_speakers() -> None:
    files = [AudioFile(fileid="a", path="", num_samples=1000)]
    with pytest.raises(ValueError, match="speaker column"):
        SameSpeakerBatchSampler(files, 1, 100, 0, 0, group_size=1)


@given(
    files=files_strategy(),
    group_size=st.integers(1, 3),
    groups_per_process=st.integers(1, 2),
    world_size=st.integers(1, 3),
    seed=st.integers(0, 2**32 - 1),
    epoch=st.integers(0, 1000),
)
def test_same_speaker_groups_and_processes(
    files: list[AudioFile], group_size: int, groups_per_process: int, world_size: int, seed: int, epoch: int
) -> None:
    """Global batches made of one-speaker groups; each process gets its slice of every global batch (whole groups),
    and all processes have the same number of batches."""
    batch_size = group_size * groups_per_process * world_size
    whole = SameSpeakerBatchSampler(files, batch_size, 100, seed, 50, group_size=group_size)
    shards = [
        SameSpeakerBatchSampler(files, batch_size, 100, seed, 50, group_size=group_size, rank=r, world_size=world_size)
        for r in range(world_size)
    ]
    for sampler in [whole, *shards]:
        sampler.set_epoch(epoch)
    for global_batch, *local_batches in zip(whole, *shards, strict=True):
        assert list(chain(*local_batches)) == global_batch
        for start in range(0, batch_size, group_size):
            assert len({files[index]["speaker"] for index, _, _ in global_batch[start : start + group_size]}) == 1


@pytest.mark.parametrize(
    ("batch_size", "group_size", "world_size", "match"),
    [(6, 1, 4, "not divisible by the number of processes"), (8, 3, 2, "not a multiple of the group size")],
)
def test_same_speaker_invalid_sizes(batch_size: int, group_size: int, world_size: int, match: str) -> None:
    files = [AudioFile(fileid="a", path="", num_samples=1000, speaker="s")]
    with pytest.raises(ValueError, match=match):
        SameSpeakerBatchSampler(files, batch_size, 100, 0, 0, group_size=group_size, world_size=world_size)


@given(lengths=st.lists(st.integers(0, 3000), min_size=1, max_size=10), world_size=st.integers(1, 3))
def test_sequential_batches_processes(lengths: list[int], world_size: int) -> None:
    files = [AudioFile(fileid=str(i), path="", num_samples=n) for i, n in enumerate(lengths)]
    batch_size = 2 * world_size
    whole = SequentialBatchSampler(files, batch_size, 100)
    shards = [SequentialBatchSampler(files, batch_size, 100, rank=r, world_size=world_size) for r in range(world_size)]
    for global_batch, *local_batches in zip(whole, *shards, strict=True):
        assert list(chain(*local_batches)) == global_batch


@given(
    lengths=st.lists(st.integers(0, 3000), min_size=1, max_size=10),
    batch_size=st.integers(1, 6),
    window_size=st.integers(50, 500),
)
def test_sequential_batches(lengths: list[int], batch_size: int, window_size: int) -> None:
    """CPC3 `sequential` sampler: batch i holds the i-th window of each of B evenly spaced parts."""
    files = [AudioFile(fileid=str(i), path="", num_samples=n) for i, n in enumerate(lengths)]
    windows = [(i, start, 0) for i, n in enumerate(lengths) for start in window_offsets(n, window_size)]
    sampler = SequentialBatchSampler(files, batch_size, window_size)
    num_batches = len(windows) // batch_size
    assert len(sampler) == num_batches
    batches = list(sampler)
    assert all(len(batch) == batch_size for batch in batches)
    for j in range(batch_size):
        assert [batch[j] for batch in batches] == windows[j * num_batches : (j + 1) * num_batches]


# Dataset and dataloader


def test_dataset(make_corpus: MakeCorpus) -> None:
    files = read_manifest(make_corpus({"s": [5000]}))
    clean = AudioWindowDataset(files, 1000)
    (window,) = clean[0, 1234, 0]  # Without augmentation, a single window (encoded once for past and future)
    assert torch.equal(window, load_audio(files[0]["path"])[:, 1234:2234])

    def transform(waveform: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        return waveform + torch.rand((), generator=generator)

    augmented = AudioWindowDataset(files, 1000, transform)
    past, future = augmented[0, 1234, 42]
    assert torch.equal(future, window)
    assert torch.equal(past, augmented[0, 1234, 42][0])  # The transform is seeded by the key
    assert not torch.equal(past, augmented[0, 1234, 43][0])


@pytest.mark.parametrize("num_workers", [0, pytest.param(2, marks=pytest.mark.slow)])
def test_build_train_dataloader(make_corpus: MakeCorpus, num_workers: int) -> None:
    manifest = make_corpus({"a": [10_000, 7000], "b": [9000]})
    loader = build_dataloader(
        manifest,
        "train",
        window_size=1000,
        batch_size=4,
        num_workers=num_workers,
        group_size=4,
        seed=3,
        max_offset=500,
    )
    sampler = loader.batch_sampler
    assert isinstance(sampler, SameSpeakerBatchSampler)
    files = read_manifest(manifest)
    batches = list(loader)
    assert len(batches) == len(sampler) > 0
    for (windows,), keys in zip(batches, sampler.batches, strict=True):
        assert windows.shape == (4, 1, 1000)
        for window, (index, start, _) in zip(windows, keys, strict=True):
            assert torch.equal(window, load_audio(files[index]["path"], start, 1000))


def test_build_validation_dataloader(make_corpus: MakeCorpus) -> None:
    manifest = make_corpus({"a": [10_000], "b": [9000]})
    loader = build_dataloader(manifest, "validation", window_size=1000, batch_size=3, num_workers=0, group_size=3)
    assert isinstance(loader.batch_sampler, SequentialBatchSampler)
    assert len(list(loader)) == (10 + 9) // 3


def test_validation_does_not_need_speakers(tmp_path: Path, write_audio: WriteAudio) -> None:
    path, _ = write_audio("a.wav", 5000)
    manifest = write_csv(tmp_path / "m.csv", "fileid,path,num_samples", [f"a,{path},5000"])
    assert (
        len(build_dataloader(manifest, "validation", window_size=1000, batch_size=5, num_workers=0, group_size=5)) == 1
    )


def test_build_dataloader_unknown_split(make_corpus: MakeCorpus) -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        build_dataloader(
            make_corpus({"a": [1000]}),
            "test",  # ty: ignore[invalid-argument-type]
            window_size=100,
            batch_size=1,
            num_workers=0,
            group_size=1,
        )


@pytest.mark.parametrize("num_workers", [0, pytest.param(2, marks=pytest.mark.slow)])
def test_dataloader_resume(make_corpus: MakeCorpus, num_workers: int) -> None:
    """Mid-epoch resume: `set_epoch(epoch, start)` makes a new loader yield the remaining batches of the epoch."""
    manifest = make_corpus({"a": [20_000], "b": [20_000]})
    build = functools.partial(
        build_dataloader,
        manifest,
        "train",
        window_size=1000,
        batch_size=2,
        num_workers=num_workers,
        group_size=2,
        seed=0,
        max_offset=500,
    )
    loader = build()
    sampler = loader.batch_sampler
    assert isinstance(sampler, SameSpeakerBatchSampler)
    sampler.set_epoch(3)
    full = list(loader)
    resumed = build()
    resumed_sampler = resumed.batch_sampler
    assert isinstance(resumed_sampler, SameSpeakerBatchSampler)
    resumed_sampler.set_epoch(3, start=5)
    assert len(resumed_sampler) == len(full)  # Length of the whole epoch
    rest = list(resumed)
    assert len(list(resumed)) == len(rest)  # Same epoch iterated again: still starts at 5 (persistent workers)
    resumed_sampler.set_epoch(4)
    assert len(list(resumed)) == len(resumed_sampler)  # Next epoch starts at 0
    assert len(rest) == len(full) - 5
    assert all(torch.equal(a[0], b[0]) for a, b in zip(rest, full[5:], strict=True))
