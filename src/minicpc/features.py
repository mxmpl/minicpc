from pathlib import Path

import torch
from tqdm import tqdm

from .data import load_audio, read_manifest
from .model import CPC

__all__ = ["extract_features"]


@torch.inference_mode()
def extract_features(model_path: str, manifest: str, output: str) -> None:
    """Extract features (output of the convolutional encoder and of each LSTM layer) of each file of the manifest.

    The output of the encoder is saved as `{output}/0/{fileid}.pt`, and the output of LSTM layer `k` (1-indexed)
    as `{output}/{k}/{fileid}.pt`.

    The model can be a minicpc checkpoint or a CPC3 checkpoint, local or remote (URL).
    The manifest has the same format as for training (CSV or JSONL, the speaker column is not needed).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CPC.from_pretrained(model_path).to(device)
    dest = Path(output).resolve()
    for file in tqdm(read_manifest(manifest)):
        waveform = load_audio(file["path"])
        layers = model.extract_features(waveform.to(device).unsqueeze(0))
        for k, features in enumerate(layers):
            dest_path = dest / str(k) / f"{file['fileid']}.pt"
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(features.squeeze(0).cpu(), dest_path)
