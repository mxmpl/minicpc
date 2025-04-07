import torch
from torch.nn import functional as F
from torchaudio import sox_effects

from .data import SAMPLE_RATE


class InvalidShapeError(ValueError):
    def __init__(self) -> None:
        super().__init__("Shape after applying effects differs by more than one frame")


class PitchReverbAugment:
    max_pitch_shift = 300
    max_reverberance = 100
    max_room_scale = 100
    high_frequency_damping = 100

    def __init__(self, random_seed: int = 0) -> None:
        self.generator = torch.Generator().manual_seed(random_seed)

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        pitch_shift = torch.randint(-self.max_pitch_shift, self.max_pitch_shift + 1, generator=self.generator)
        reverberance = torch.randint(0, self.max_reverberance + 1, generator=self.generator)
        room_scale = torch.randint(0, self.max_room_scale + 1, generator=self.generator)
        effects = [
            ["pitch", str(pitch_shift)],
            ["rate", str(SAMPLE_RATE)],
            ["reverb", str(reverberance), str(self.high_frequency_damping), str(room_scale)],
            ["channels", "1"],
            ["dither"],
        ]
        transformed = sox_effects.apply_effects_tensor(waveform, SAMPLE_RATE, effects)[0]
        if transformed.shape == waveform.shape:
            return transformed
        if transformed.shape[1] == waveform.shape[1] + 1:
            return transformed[:, :-1]
        if transformed.shape[1] == waveform.shape[1] - 1:
            return F.pad(transformed, (0, 1))
        raise InvalidShapeError
