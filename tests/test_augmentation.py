import shutil
import subprocess  # noqa: S404

import numpy as np
import pytest
import torch
from conftest import MakeCorpus, random_pcm16
from hypothesis import given
from hypothesis import strategies as st

from fastcpc.augmentation import SAMPLE_RATE, PitchReverbAugment, SoxError
from fastcpc.data import SameSpeakerBatchSampler, build_dataloader, load_audio, read_manifest

pytestmark = pytest.mark.skipif(shutil.which("sox") is None, reason="sox command line tool not found")


@pytest.fixture(scope="module")
def augment() -> PitchReverbAugment:
    return PitchReverbAugment()


def waveform(num_samples: int, seed: int = 0) -> torch.Tensor:
    return random_pcm16(num_samples, seed=seed) * 0.3


def raw_sox(augment: PitchReverbAugment, x: torch.Tensor, effects: list[str], output_type: str) -> bytes:
    command = [augment.sox, "-q", "-R", "-t", "f32", "-r", str(SAMPLE_RATE), "-c", "1", "-", "-t", output_type, "-"]
    result = subprocess.run([*command, *effects], input=x.numpy().tobytes(), capture_output=True, check=True)  # noqa: S603
    return result.stdout


def forced_length(x: np.ndarray, num_samples: int) -> np.ndarray:
    return np.pad(x[:num_samples], (0, max(0, num_samples - len(x))))


def wavaugment(augment: PitchReverbAugment, x: torch.Tensor, effects: list[str]) -> np.ndarray:
    """One WavAugment 357b2f9 `EffectChain.apply`: int32 output divided by 2**31, forced to the input length."""
    output = np.frombuffer(raw_sox(augment, x, effects, "s32"), np.int32).astype(np.float32) / 2**31
    return forced_length(output, x.shape[-1])


@given(num_samples=st.integers(1000, 30_000), seed=st.integers(0, 2**63 - 1))
def test_output_shape(augment: PitchReverbAugment, num_samples: int, seed: int) -> None:
    x = waveform(num_samples, seed=seed % 1000)
    y = augment(x, torch.Generator().manual_seed(seed))
    assert y.shape == x.shape
    assert y.dtype == torch.float32
    assert y.abs().max() <= 1


def test_output_length_is_forced(augment: PitchReverbAugment) -> None:
    """sox sometimes outputs one sample more or less: the augmentation must still return the input length."""
    x = waveform(20480)
    raw_lengths = set()
    for seed in range(100):
        command = augment.command(*augment.sample_parameters(torch.Generator().manual_seed(seed)))
        raw_lengths.add(len(raw_sox(augment, x, command[command.index("pitch") :], "s32")) // 4)
        assert augment(x, torch.Generator().manual_seed(seed)).shape == x.shape
    assert raw_lengths - {20480}, "No length mismatch reproduced, the test does not cover padding / trimming"


def test_deterministic_given_generator(augment: PitchReverbAugment) -> None:
    x = waveform(20480)
    y = augment(x, torch.Generator().manual_seed(1))
    assert torch.equal(y, augment(x, torch.Generator().manual_seed(1)))
    assert not torch.equal(y, augment(x, torch.Generator().manual_seed(2)))
    assert not torch.allclose(y, x, atol=1e-2)


def test_parameter_ranges(augment: PitchReverbAugment) -> None:
    """CPC3 draws with `np.random.randint`: upper bounds are exclusive."""
    generator = torch.Generator().manual_seed(0)
    cents, rooms = zip(*(augment.sample_parameters(generator) for _ in range(20_000)), strict=True)
    assert (min(cents), max(cents)) == (-300, 299)
    assert (min(rooms), max(rooms)) == (0, 99)


@pytest.mark.parametrize("seed", range(40))
def test_matches_cpc3(augment: PitchReverbAugment, seed: int) -> None:
    """CPC3 (`PitchAugment` then `ReverbAugment`): two WavAugment chains, with a float32 tensor in between."""
    x = waveform(20480, seed=seed)
    n = x.shape[1]
    cents, room_scale = augment.sample_parameters(torch.Generator().manual_seed(seed))
    pitch = ["pitch", str(cents), "rate", "16000", "dither"]
    pitched = wavaugment(augment, x, pitch)
    expected = wavaugment(
        augment, torch.from_numpy(pitched), ["reverb", "100", "100", str(room_scale), "channels", "1", "dither"]
    )
    y = augment(x, torch.Generator().manual_seed(seed))[0].numpy()
    np.testing.assert_allclose(y[:-1], expected[:-1], rtol=0, atol=5e-7)
    pitch_is_short = len(raw_sox(augment, x, pitch, "s32")) // 4 < n
    if not pitch_is_short:  # Otherwise CPC3 pads the pitch output with a zero before the reverb
        np.testing.assert_allclose(y[-1], expected[-1], rtol=0, atol=5e-7)


def test_dither_is_a_no_op_at_32_bits(augment: PitchReverbAugment) -> None:
    x = waveform(20480, seed=1)
    effects = ["pitch", "123", "rate", "16000", "reverb", "100", "100", "45", "channels", "1"]
    assert raw_sox(augment, x, [*effects, "dither"], "s32") == raw_sox(augment, x, effects, "s32")


def test_missing_sox() -> None:
    with pytest.raises(SoxError, match="not found"):
        PitchReverbAugment(sox="no-such-sox-binary")


def test_sox_failure_raises() -> None:
    broken = PitchReverbAugment()
    broken.sox = shutil.which("false") or "/bin/false"
    with pytest.raises(SoxError, match="failed"):
        broken(waveform(1000), torch.Generator())


def test_rejects_non_mono(augment: PitchReverbAugment) -> None:
    with pytest.raises(ValueError, match="mono"):
        augment(torch.zeros(2, 1000), torch.Generator())


@pytest.mark.parametrize("num_workers", [0, pytest.param(2, marks=pytest.mark.slow)])
def test_augmented_dataloader(make_corpus: MakeCorpus, num_workers: int) -> None:
    """Only the past is augmented, and the result does not depend on the number of workers."""
    manifest = make_corpus({"a": [10_000, 7000], "b": [9000]})
    kwargs = {
        "window_size": 2000,
        "batch_size": 2,
        "group_size": 2,
        "seed": 3,
        "max_offset": 500,
        "augment_past": True,
    }
    loader = build_dataloader(manifest, "train", num_workers=num_workers, **kwargs)
    sampler = loader.batch_sampler
    assert isinstance(sampler, SameSpeakerBatchSampler)
    files = read_manifest(manifest)
    batches = list(loader)
    assert batches
    for (past, future), keys in zip(batches, sampler.batches, strict=True):
        assert past.shape == future.shape == (2, 1, 2000)
        for p, f, (index, start, _) in zip(past, future, keys, strict=True):
            assert torch.equal(f, load_audio(files[index]["path"], start, 2000))
            assert not torch.equal(p, f)
    reference = list(build_dataloader(manifest, "train", num_workers=0, **kwargs))
    for (past, _), (expected, _) in zip(batches, reference, strict=True):
        assert torch.equal(past, expected)
