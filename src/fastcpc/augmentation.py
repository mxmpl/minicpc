import torch
from torch import Tensor

__all__ = ["PitchReverbAugment"]


class PitchReverbAugment:
    """CPC3 `--augment_type pitch artificial_reverb` augmentation of the past.

    CPC3 (WavAugment, sox): pitch shift uniform in [-300, 300) cents, resampled to 16 kHz, then Freeverb-style
    reverb with reverberance 100, HF damping 100 and room scale uniform in [0, 100).

    TODO: torchaudio >= 2.9 removed `sox_effects`; a replacement backend has not been chosen yet (see PLAN.md).
    """

    max_pitch_shift = 300  # cents
    max_room_scale = 100
    reverberance = 100
    high_frequency_damping = 100

    def __init__(self) -> None:
        msg = "Pitch + reverb augmentation has no backend since torchaudio dropped sox_effects (see PLAN.md)"
        raise NotImplementedError(msg)

    def __call__(self, waveform: Tensor, generator: torch.Generator) -> Tensor:
        raise NotImplementedError
