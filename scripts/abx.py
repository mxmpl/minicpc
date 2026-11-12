import argparse
import contextlib
import gzip
import os
import re
import shutil
from collections import Counter
from os import PathLike
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import orjson
import torch
from fastabx import zerospeech_abx
from filelock import FileLock
from tqdm import tqdm

from fastcpc import CPC
from fastcpc.data import load_audio
from fastcpc.registry import PRETRAINED
from fastcpc.utils import is_url, write_jsonl

AUDIO_EXTENSIONS = frozenset({".wav", ".flac", ".mp3", ".ogg", ".opus"})


def find_files(path_audio: Path) -> list[Path]:
    root = Path(path_audio)
    if not root.is_dir():
        raise NotADirectoryError(root)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file())
    if not files:
        raise FileNotFoundError(f"No audio file ({', '.join(sorted(AUDIO_EXTENSIONS))}) found in {root}")
    if duplicates := [stem for stem, n in Counter(p.stem for p in files).items() if n > 1]:
        raise ValueError(f"Duplicate file ids in {root}: {duplicates[:5]}")
    return files


def get_model_name(path_model: str | PathLike) -> str:
    if isinstance(path_model, str) and path_model in PRETRAINED:
        return path_model
    if isinstance(path_model, str) and is_url(path_model):
        return Path(urlparse(path_model).path).stem
    path = Path(path_model).resolve()
    if re.fullmatch(r"checkpoint_\d+", path.stem):  # CPC3: <condition>/<split>/checkpoint_<epoch>.pt
        return f"{path.parent.parent.name}/{path.parent.name}"
    if re.fullmatch(r"epoch_\d+|checkpoint", path.stem):
        return f"{path.parent.name}-{path.stem}"
    return path.stem


def already_scored(path_jsonl: Path, model: str, item: str) -> bool:
    if not path_jsonl.is_file():
        return False
    with FileLock(path_jsonl.with_suffix(".jsonl.lock")), path_jsonl.open("rb") as f:
        return any((r := orjson.loads(line))["model"] == model and r["item"] == item for line in f if line.strip())


def append_jsonl(path_jsonl: Path, lines: list[dict]) -> None:
    with FileLock(path_jsonl.with_suffix(".jsonl.lock")), path_jsonl.open("ab") as f:
        for infos in lines:
            write_jsonl(f, infos)


def main(
    path_model: str | PathLike,
    path_item: Path,
    path_audio: Path,
    path_scores: Path,
    path_features: Path,
    *,
    context: Literal["within", "any"] = "within",
    max_size_group: int = 10,
    max_x_across: int = 5,
) -> None:
    name = get_model_name(path_model)
    path_scores = Path(path_scores)
    path_jsonl = path_scores / "scores.jsonl"
    if already_scored(path_jsonl, name, path_item.stem):
        print(f"{name}: {path_item.stem} already scored, skipping")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CPC.from_pretrained(path_model).to(device)
    dest = Path(path_features).resolve()
    files = find_files(path_audio)
    num_layers = 0
    with torch.inference_mode():
        for file in tqdm(files):
            waveform = load_audio(file)
            layers = model.extract_features(waveform.to(device).unsqueeze(0))
            num_layers = len(layers)
            for k, features in enumerate(layers):
                dest_path = dest / str(k) / f"{file.stem}.pt"
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(features.squeeze(0).cpu(), dest_path)

    path_scores.mkdir(exist_ok=True, parents=True)
    results = []
    for layer in range(num_layers):
        for speaker in ("within", "across"):
            print(f"Layer {layer}, {speaker} speaker")
            metric = f"abx_{speaker}_speaker_{context}_context"
            path_csv = path_scores / f"details_{name.replace('/', '_')}_{path_item.stem}_{layer}_{metric}.csv"
            score = zerospeech_abx(
                path_item,
                dest / str(layer),
                max_size_group=max_size_group,
                max_x_across=max_x_across,
                speaker=speaker,
                context=context,
                frequency=100,
                write_csv=path_csv,
            )
            with path_csv.open("rb") as src, gzip.open(path_csv.with_suffix(".csv.gz"), "wb") as dst:
                shutil.copyfileobj(src, dst)
            path_csv.unlink()
            results.append({"model": name, "item": path_item.stem, "layer": layer, "metric": metric, "score": score})
        shutil.rmtree(dest / str(layer))
    with contextlib.suppress(OSError):
        dest.rmdir()
    append_jsonl(path_jsonl, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=str, help="path, URL or registered name of the model checkpoint")
    parser.add_argument("item", type=Path, help="path to the item file")
    parser.add_argument("audio", type=Path, help="path to the audio files")
    parser.add_argument("scores", type=Path, help="path to the scores directory")
    parser.add_argument(
        "--features",
        type=Path,
        required=os.getenv("JOBSCRATCH") is None,
        default=os.getenv("JOBSCRATCH"),
        help="features temporary directory (defaults to $JOBSCRATCH)",
    )
    parser.add_argument("--context", choices=["within", "any"], default="within")
    parser.add_argument("--max-size-group", type=int, default=10)
    parser.add_argument("--max-x-across", type=int, default=5)
    parser.add_argument("--with-bug", action="store_true", help="if toggled, compute ABX with the Libri-light bug")
    args = parser.parse_args()

    os.environ["FASTABX_WITH_LIBRILIGHT_BUG"] = "1" if args.with_bug else "0"
    main(
        args.model,
        args.item,
        args.audio,
        args.scores,
        args.features,
        context=args.context,
        max_size_group=args.max_size_group,
        max_x_across=args.max_x_across,
    )
