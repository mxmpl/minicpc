import shutil
import subprocess  # noqa: S404

import numpy as np
import torch
from torch import Tensor

__all__ = ["PitchReverbAugment", "SoxError"]

SAMPLE_RATE = 16_000


class SoxError(RuntimeError):
    pass


class PitchReverbAugment:
    """CPC3 `--augment_type pitch artificial_reverb` augmentation of the past, with the sox command line tool.

    CPC3 (WavAugment 357b2f9, libsox): pitch shift uniform in [-300, 300) cents, resampled to 16 kHz, then reverb
    with reverberance 100, HF damping 100 and room scale uniform in [0, 100). WavAugment ignores the `precision` of
    `target_info`: sox always outputs 32-bit integers (divided by 2**31), so the `dither` effects are no-ops and are
    left out here. Each of CPC3's two chains is forced to the input length (zero padding or trimming).

    Here, one sox process per window runs a single chain. Compared with CPC3's two chains (checked with sox 14.4.2):
    differences up to ~3e-7 (CPC3 rounds to float32 between the chains), and the last sample differs when the pitch
    output is one sample short (CPC3 pads it with a zero before the reverb). Bitwise parity would need two sox
    processes per window.
    """

    max_pitch_shift = 300  # cents
    max_room_scale = 100
    reverberance = 100
    high_frequency_damping = 100

    def __init__(self, sox: str = "sox") -> None:
        if (path := shutil.which(sox)) is None:
            raise SoxError(f"Pitch + reverb augmentation needs the sox command line tool, {sox!r} not found")
        self.sox = path
        self(torch.zeros(1, SAMPLE_RATE), torch.Generator().manual_seed(0))  # Fail now rather than in a worker

    def sample_parameters(self, generator: torch.Generator) -> tuple[int, int]:
        cents = torch.randint(-self.max_pitch_shift, self.max_pitch_shift, (), generator=generator)
        room_scale = torch.randint(0, self.max_room_scale, (), generator=generator)
        return int(cents), int(room_scale)

    def command(self, cents: int, room_scale: int) -> list[str]:
        return [
            *(self.sox, "-q", "-R"),  # -R: repeatable output (no effect without dither)
            *("-t", "f32", "-r", str(SAMPLE_RATE), "-c", "1", "-"),  # Input: raw float32 on stdin
            *("-t", "s32", "-"),  # Output: raw int32 on stdout, as WavAugment
            *("pitch", str(cents), "rate", str(SAMPLE_RATE)),
            *("reverb", str(self.reverberance), str(self.high_frequency_damping), str(room_scale)),
            *("channels", "1"),
        ]

    def __call__(self, waveform: Tensor, generator: torch.Generator) -> Tensor:
        if waveform.ndim != 2 or waveform.shape[0] != 1:
            raise ValueError(f"Expected a mono waveform of shape (1, num_samples), got {tuple(waveform.shape)}")
        command = self.command(*self.sample_parameters(generator))
        audio = waveform.numpy(force=True).astype(np.float32).tobytes()
        result = subprocess.run(command, input=audio, capture_output=True, check=False)  # noqa: S603
        if result.returncode != 0:
            raise SoxError(f"{' '.join(command)} failed ({result.returncode}): {result.stderr.decode().strip()}")
        output = torch.from_numpy(np.frombuffer(result.stdout, dtype=np.int32).astype(np.float32) / 2**31)
        num_samples = waveform.shape[1]
        output = torch.nn.functional.pad(output[:num_samples], (0, max(0, num_samples - len(output))))
        return output.unsqueeze(0)
