from pathlib import Path

import torch
from tqdm import tqdm

from .data import load_audio, read_manifest
from .model import CPC

__all__ = ["extract_features"]


@torch.inference_mode()
def extract_features(model_path: str, manifest: str, output: str) -> None:
    """Extract features (output of the LSTM) of each file of the manifest, saved as `{output}/{fileid}.pt`.

    The model can be a fastcpc checkpoint or a CPC3 checkpoint, local or remote (URL).
    The manifest has the same format as for training (CSV or JSONL, the speaker column is not needed).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CPC.from_pretrained(model_path).eval().to(device)
    dest = Path(output).resolve()
    for file in tqdm(read_manifest(manifest)):
        waveform = load_audio(file["path"])
        features = model.extract_features(waveform.to(device).unsqueeze(0)).squeeze(0).cpu()
        dest_path = dest / f"{file['fileid']}.pt"
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(features, dest_path)
