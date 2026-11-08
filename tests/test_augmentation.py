import contextlib
import shutil
import subprocess  # noqa: S404
import sys

import numpy as np
import pytest
import torch
from conftest import MakeCorpus, random_pcm16
from hypothesis import given
from hypothesis import strategies as st

pytest.importorskip("sox_effects")

from sox_effects import EffectChain

from fastcpc.augmentation import SAMPLE_RATE, PitchReverbAugment, forced_length
from fastcpc.data import SameSpeakerBatchSampler, build_dataloader, load_audio, read_manifest

needs_sox_cli = pytest.mark.skipif(shutil.which("sox") is None, reason="sox command line tool not found")


@pytest.fixture(scope="module")
def augment() -> PitchReverbAugment:
    return PitchReverbAugment()


def waveform(num_samples: int, seed: int = 0) -> torch.Tensor:
    return random_pcm16(num_samples, seed=seed) * 0.3


def sox_cli(x: torch.Tensor, effects: list[list[str]], output_type: str) -> np.ndarray:
    """One chain with the sox command line tool, output forced to the input length (as WavAugment)."""
    command = ["sox", "-q", "-R", "-t", "f32", "-r", str(SAMPLE_RATE), "-c", "1", "-", "-t", output_type, "-"]
    result = subprocess.run(  # noqa: S603
        [*command, *(arg for effect in effects for arg in effect)],
        input=x.numpy().tobytes(),
        capture_output=True,
        check=True,
    )
    if output_type == "f32":
        output = np.frombuffer(result.stdout, np.float32)
    else:  # WavAugment 357b2f9: int32 output divided by 2**31
        output = np.frombuffer(result.stdout, np.int32).astype(np.float32) / 2**31
    return np.pad(output[: x.shape[1]], (0, max(0, x.shape[1] - len(output))))


def two_chains_cli(augment: PitchReverbAugment, x: torch.Tensor, seed: int, output_type: str) -> np.ndarray:
    """CPC3's chains, written out as in `PitchAugment` and `ReverbAugment`."""
    cents, room_scale = augment.sample_parameters(torch.Generator().manual_seed(seed))
    pitch = [["pitch", str(cents)], ["rate", "16000"], ["dither"]]
    reverb = [["reverb", "100", "100", str(room_scale)], ["channels", "1"], ["dither"]]
    pitched = torch.from_numpy(sox_cli(x, pitch, output_type)).unsqueeze(0)
    return sox_cli(pitched, reverb, output_type)


@given(num_samples=st.integers(1000, 30_000), seed=st.integers(0, 2**63 - 1))
def test_output_shape(augment: PitchReverbAugment, num_samples: int, seed: int) -> None:
    x = waveform(num_samples, seed=seed % 1000)
    y = augment(x, torch.Generator().manual_seed(seed))
    assert y.shape == x.shape
    assert y.dtype == torch.float32
    assert y.abs().max() <= 1


def test_output_length_is_forced(augment: PitchReverbAugment) -> None:
    """The pitch chain sometimes outputs one sample more or less: each chain must return the input length."""
    x = waveform(20480)
    raw_lengths = set()
    for seed in range(100):
        pitch, _ = augment.chains(*augment.sample_parameters(torch.Generator().manual_seed(seed)))
        pitched = pitch.apply(x, SAMPLE_RATE)[0]
        raw_lengths.add(pitched.shape[1])
        assert forced_length(pitched, 20480).shape == x.shape
        assert augment(x, torch.Generator().manual_seed(seed)).shape == x.shape
    assert {20479, 20481} <= raw_lengths, (
        "Length mismatches not reproduced, the test does not cover padding / trimming"
    )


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


@needs_sox_cli
@pytest.mark.parametrize("seed", range(20))
def test_bitwise_equal_to_sox_cli(augment: PitchReverbAugment, seed: int) -> None:
    """Same libsox computation as the command line tool with float32 input and output."""
    x = waveform(20480, seed=seed)
    y = augment(x, torch.Generator().manual_seed(seed))[0].numpy()
    np.testing.assert_array_equal(y, two_chains_cli(augment, x, seed, "f32"))


@needs_sox_cli
@pytest.mark.parametrize("seed", range(40))
def test_matches_cpc3(augment: PitchReverbAugment, seed: int) -> None:
    """CPC3 (`PitchAugment` then `ReverbAugment`): two WavAugment chains, int32 sox output divided by 2**31."""
    x = waveform(20480, seed=seed)
    y = augment(x, torch.Generator().manual_seed(seed))[0].numpy()
    np.testing.assert_allclose(y, two_chains_cli(augment, x, seed, "s32"), rtol=0, atol=2e-6)


def test_dither_is_a_no_op_at_32_bits() -> None:
    x = waveform(20480, seed=1)
    chain = EffectChain().pitch(123).rate(16000).reverb(100, 100, 45).channels(1)
    assert torch.equal(chain.dither().apply(x, SAMPLE_RATE)[0], chain.apply(x, SAMPLE_RATE)[0])


def test_missing_sox_effects(make_corpus: MakeCorpus, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only needed with augmentation, and missing before the workers start."""
    monkeypatch.setitem(sys.modules, "sox_effects", None)
    monkeypatch.delitem(sys.modules, "fastcpc.augmentation")
    manifest = make_corpus({"a": [10_000]})
    for augment_past in [False, True]:
        with pytest.raises(ImportError, match="sox_effects") if augment_past else contextlib.nullcontext():
            build_dataloader(
                manifest,
                "train",
                window_size=2000,
                batch_size=2,
                group_size=2,
                num_workers=0,
                augment_past=augment_past,
            )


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
