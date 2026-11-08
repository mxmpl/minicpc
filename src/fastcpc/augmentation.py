import torch
from sox_effects import EffectChain
from torch import Tensor
from torch.nn import functional as F

__all__ = ["PitchReverbAugment"]

SAMPLE_RATE = 16_000


def forced_length(waveform: Tensor, num_samples: int) -> Tensor:
    return F.pad(waveform[:, :num_samples], (0, max(0, num_samples - waveform.shape[1])))


class PitchReverbAugment:
    def __init__(
        self,
        *,
        max_pitch_shift: int = 300,
        max_room_scale: int = 100,
        reverberance: int = 100,
        high_frequency_damping: int = 100,
    ) -> None:
        self.max_pitch_shift = max_pitch_shift
        self.max_room_scale = max_room_scale
        self.reverberance = reverberance
        self.high_frequency_damping = high_frequency_damping

    def sample_parameters(self, generator: torch.Generator) -> tuple[int, int]:
        cents = torch.randint(-self.max_pitch_shift, self.max_pitch_shift, (), generator=generator)
        room_scale = torch.randint(0, self.max_room_scale, (), generator=generator)
        return int(cents), int(room_scale)

    def chains(self, cents: int, room_scale: int) -> tuple[EffectChain, EffectChain]:
        pitch = EffectChain().pitch(cents).rate(SAMPLE_RATE)
        reverb = EffectChain().reverb(self.reverberance, self.high_frequency_damping, room_scale).channels(1)
        return pitch, reverb

    def __call__(self, waveform: Tensor, generator: torch.Generator) -> Tensor:
        if waveform.ndim != 2 or waveform.shape[0] != 1:
            raise ValueError(f"Expected a mono waveform of shape (1, num_samples), got {tuple(waveform.shape)}")
        num_samples = waveform.shape[1]
        waveform = waveform.float()
        for chain in self.chains(*self.sample_parameters(generator)):
            waveform = forced_length(chain.apply(waveform, SAMPLE_RATE)[0], num_samples)
        return waveform
