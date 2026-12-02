"""Registry of pretrained checkpoints, downloaded once into the torch hub directory and checked against a SHA-256."""

import fnmatch
import functools
import io
import shutil
import tarfile
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from importlib.resources import files
from os import PathLike
from pathlib import Path, PurePosixPath
from typing import IO
from urllib.parse import urljoin, urlparse

import polars as pl
from torch.hub import download_url_to_file, get_dir

from .config import CONFIG_FILE
from .convert import CPC3_ARGS_FILE

__all__ = ["PRETRAINED", "Pretrained", "fetch_pretrained", "list_pretrained"]


@dataclass(frozen=True)
class Pretrained:
    url: str
    description: str
    sha256: str = field(kw_only=True)
    member: str | None = field(default=None, kw_only=True)
    sidecars: dict[str, str] = field(default_factory=dict, kw_only=True)

    @property
    def filename(self) -> str:
        """Name of the checkpoint file."""
        return PurePosixPath(self.member or urlparse(self.url).path).name


_LIBRILIGHT = "https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints"
_GSLM = "https://dl.fbaipublicfiles.com/textless_nlp/gslm/cpc"
_ZEROSPEECH = "https://download.zerospeech.com/models/2021_baseline.checkpoints.tar.gz"
_ZEROSPEECH_SHA256 = "6532f822c4c5d4dec5699ac321cb7bf37587d69f2f88e9cebfdf94c4069d5e53"
_BABYSLM = "https://cognitive-ml.fr/downloads/baby-slm/models/STELA"

PRETRAINED: dict[str, Pretrained] = {
    "librilight-60k": Pretrained(
        f"{_LIBRILIGHT}/60k_epoch4-d0f474de.pt",
        "Libri-light baseline, trained on Libri-light 60k hours (no predictor)",
        sha256="d0f474de968c7243c20f43dee1626681618f2f150d3e638e82b79e22563b17f1",
    ),
    "librilight-6k": Pretrained(
        f"{_LIBRILIGHT}/6k_epoch30-9df0493c.pt",
        "Libri-light baseline, trained on Libri-light 6k hours (no predictor)",
        sha256="9df0493cbeb26c16cbc34b96e7a62740aaa8bf9ad035057222e44bd6e8277e1b",
    ),
    "librilight-600h": Pretrained(
        f"{_LIBRILIGHT}/600h-bdd7ced6.pt",
        "Libri-light baseline, trained on Libri-light 600 hours (no predictor)",
        sha256="bdd7ced6a254381b589926fd32bf12dd747d4082c5d0ea350e44aec2c5052fc5",
    ),
    "gslm-cpc-big-6k": Pretrained(
        f"{_GSLM}/cpc_big_ll6kh_top_ctc.pt",
        "CPC big of GSLM, trained on 6k hours of Libri-light filtered with a CTC model (no predictor)",
        sha256="73155dad5d7c986fe7b7f548050060a8e9cc9a0ffd111a22932f38c3e617c5b8",
    ),
    "zr2021-cpc-big-6k": Pretrained(
        _ZEROSPEECH,
        "CPC big of the ZeroSpeech 2021 baseline, trained on 6k hours of Libri-light filtered with a CTC model",
        sha256=_ZEROSPEECH_SHA256,
        member="checkpoints/CPC-big-kmeans50/cpc_ll6k/checkpoint_32.pt",
    ),
    "zr2021-cpc-small-ls100": Pretrained(
        _ZEROSPEECH,
        "CPC small of the ZeroSpeech 2021 baseline, trained on LibriSpeech train-clean-100",
        sha256=_ZEROSPEECH_SHA256,
        member="checkpoints/CPC-small-kmeans50/cpc_ls100/checkpoint_170.pt",
    ),
    "stela-audiobooks-1024h": Pretrained(
        f"{_BABYSLM}/stela_audiobooks_1024h.zip",
        "CPC small of the speech-biased learner of Lavechin et al. (2024, Cognition), used in BabySLM, "
        "trained on 1,024 hours of English audiobooks (LibriVox)",
        sha256="3b8d5b8fbcaf5b8bcc42d9f0742640fbc8ca5a112e6d0f506d7564b68ae33995",
        member="stela_audiobooks_1024h/cpc_small/checkpoint_22.pt",
    ),
    "stela-seedlings-1024h": Pretrained(
        f"{_BABYSLM}/stela_seedlings_1024h.zip",
        "CPC small of STELA (BabySLM), trained on 1,024 hours of child-centered long-form recordings (SEEDLingS)",
        sha256="4fd783b431ba8806d3025e073765b7350ebafc3ed7e240f6d20449309df9e662",
        member="stela_seedlings_1024h/cpc_small/checkpoint_39.pt",
    ),
    "stela-providence-128h": Pretrained(
        f"{_BABYSLM}/stela_providence_128h.zip",
        "CPC small of STELA (BabySLM), trained on 128 hours of child-parent interactions (Providence)",
        sha256="800a9ae4134f593dc5044469f02e7cd8c34731fd7fd8c6e45650604719d485ca",
        member="stela_providence_128h/cpc_small/checkpoint_125.pt",
    ),
}

_IPL_PREFIX = "ipl:"
_IPL_URL = "https://huggingface.co/mpoli/initial-phonetic-learning/resolve/main/"
_IPL_INDEX = files("minicpc") / "ipl_index.jsonl.zst"


@functools.cache
def _ipl_models() -> dict[str, Pretrained]:
    description = "Poli et al. (2025), Modeling the initial state of early phonetic learning in infants"
    rows = pl.read_ndjson(io.BytesIO(_IPL_INDEX.read_bytes())).iter_rows(named=True)
    return {
        _IPL_PREFIX + row["name"]: Pretrained(
            urljoin(_IPL_URL, row["path"]),
            f"{description}: {row['name']}",
            sha256=row["sha256"],
            sidecars={CPC3_ARGS_FILE: row["args_sha256"]},
        )
        for row in rows
    }


def list_pretrained(pattern: str = "*") -> dict[str, Pretrained]:
    """Pretrained models whose name matches the shell-style `pattern`, by name.

    The `ipl:` models are only listed if `pattern` starts with `ipl:`, e.g. `ipl:scratch_eng-*`."""
    models = _ipl_models() if pattern.startswith(_IPL_PREFIX) else PRETRAINED
    return {name: models[name] for name in fnmatch.filter(models, pattern)}


def _get_pretrained(name: str) -> Pretrained:
    if name in PRETRAINED:
        return PRETRAINED[name]
    if name.startswith(_IPL_PREFIX) and name in _ipl_models():
        return _ipl_models()[name]
    msg = f"Unknown pretrained model {name!r}: see `python -m minicpc list`"
    raise KeyError(msg)


def _cache_dir(name: str, entry: Pretrained) -> Path:
    """Local directory of the checkpoint `name`. It changes when the checksum of the checkpoint changes."""
    directory = Path(get_dir()).joinpath("minicpc", *name.replace(":", "/").split("/"))
    return directory.with_name(f"{directory.name}-{entry.sha256[:8]}")


def fetch_pretrained(name: str, *, progress: bool = True) -> Path:
    """Download the pretrained checkpoint `name` if needed, and return its local path.

    The downloaded file must match the registered SHA-256. The checkpoint is written last, so that an interrupted
    fetch is resumed by the next call. An archive is extracted (all the registered checkpoints it holds, with their
    sidecar files) and then deleted.
    """
    entry = _get_pretrained(name)
    directory = _cache_dir(name, entry)
    path = directory / entry.filename
    if path.is_file():
        return path
    directory.mkdir(parents=True, exist_ok=True)
    if entry.member is None:
        for sidecar, sha256 in entry.sidecars.items():
            download_url_to_file(urljoin(entry.url, sidecar), str(directory / sidecar), sha256, progress=False)
        download_url_to_file(entry.url, str(path), entry.sha256, progress=progress)
        return path
    archive = directory / PurePosixPath(urlparse(entry.url).path).name
    if not archive.is_file():  # Else left over by an interrupted extraction, and already checked
        download_url_to_file(entry.url, str(archive), entry.sha256, progress=progress)
    targets = {
        PurePosixPath(other.member): _cache_dir(other_name, other)
        for other_name, other in PRETRAINED.items()
        if other.member is not None and other.url == entry.url
    }
    _extract(archive, targets)
    archive.unlink()
    return path


def resolve_pretrained(path: str | PathLike) -> str | PathLike:
    """Local path of the checkpoint if `path` is the name of a pretrained model (fetched if needed), else `path`."""
    if isinstance(path, str) and (path in PRETRAINED or path.startswith(_IPL_PREFIX)):
        return fetch_pretrained(path)
    return path


def _extract(archive: Path, targets: dict[PurePosixPath, Path]) -> None:
    """Extract each checkpoint of `archive` in `targets`, with its sidecar files, into its directory.

    Each checkpoint is written as `.part` file, renamed once everything is extracted."""
    destinations = {}
    for member, directory in targets.items():
        directory.mkdir(parents=True, exist_ok=True)
        destinations[member] = directory / f"{member.name}.part"
        destinations |= {member.parent / sidecar: directory / sidecar for sidecar in (CONFIG_FILE, CPC3_ARGS_FILE)}
    for name, file in _archive_files(archive, set(destinations)):
        with destinations[name].open("wb") as out:
            shutil.copyfileobj(file, out)
    for member, directory in targets.items():
        if not destinations[member].is_file():
            msg = f"{member} not found in {archive}"
            raise FileNotFoundError(msg)
        destinations[member].replace(directory / member.name)


def _archive_files(archive: Path, wanted: set[PurePosixPath]) -> Iterator[tuple[PurePosixPath, IO[bytes]]]:
    """Regular files of `archive` whose normalized path is in `wanted`, in one pass (tar.gz cannot seek back)."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zip_file:
            for info in zip_file.infolist():
                if not info.is_dir() and (name := PurePosixPath(info.filename)) in wanted:
                    with zip_file.open(info) as file:
                        yield name, file
        return
    with tarfile.open(archive) as tar_file:
        for info in tar_file:
            if info.isfile() and (name := PurePosixPath(info.name)) in wanted:
                file = tar_file.extractfile(info)
                if file is not None:
                    yield name, file
