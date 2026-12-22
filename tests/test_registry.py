import dataclasses
import hashlib
import json
import re
import shutil
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest
import torch
from reference import build_cpc3, cpc3_args, save_cpc3_checkpoint

from minicpc import registry
from minicpc.__main__ import main
from minicpc.config import CONFIG_FILE, Config, CPCConfig
from minicpc.convert import CPC3_ARGS_FILE
from minicpc.model import CPC
from minicpc.registry import PRETRAINED, Pretrained, fetch_pretrained, list_pretrained

SHA256 = re.compile(r"[0-9a-f]{64}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_same_weights(loaded: CPC, model: CPC) -> None:
    assert loaded.cfg == model.cfg
    for (name, x), (_, y) in zip(loaded.state_dict().items(), model.state_dict().items(), strict=True):
        assert torch.equal(x, y), name


def save_run(directory: Path, cfg: CPCConfig, *, seed: int = 0) -> CPC:
    """Save a model as `directory / "epoch_1.pt"` with its config, as a training run does."""
    torch.manual_seed(seed)
    model = CPC(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "epoch_1.pt")
    run = Config(run_dir=str(directory), train_manifest="train.csv", val_manifest="val.csv", model=cfg)
    (directory / CONFIG_FILE).write_text(json.dumps(dataclasses.asdict(run)), encoding="utf-8")
    return model


def test_registered_entries() -> None:
    for name, entry in PRETRAINED.items():
        assert entry.url.startswith("https://"), name
        assert SHA256.fullmatch(entry.sha256), name
        assert entry.filename.endswith(".pt"), name
    archives = {(entry.url, entry.sha256) for entry in PRETRAINED.values() if entry.member is not None}
    assert len(archives) == len({url for url, _ in archives})  # Entries of the same archive agree on its checksum


def test_shipped_ipl_index() -> None:
    models = list_pretrained("ipl:*")
    assert len(models) == 630
    for name, entry in models.items():
        assert entry.url.endswith(f"/checkpoints/{name.removeprefix('ipl:')}/{entry.filename}"), name
        assert SHA256.fullmatch(entry.sha256), name
        assert entry.sidecars.keys() == {CPC3_ARGS_FILE}, name
        assert SHA256.fullmatch(entry.sidecars[CPC3_ARGS_FILE]), name


def test_fetch_url(http_root: tuple[str, Path], tiny_config: CPCConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    url, root = http_root
    model = save_run(root, tiny_config)
    sidecars = {CONFIG_FILE: sha256(root / CONFIG_FILE)}
    entry = Pretrained(f"{url}/epoch_1.pt", "test", sha256=sha256(root / "epoch_1.pt"), sidecars=sidecars)
    monkeypatch.setitem(PRETRAINED, "tiny", entry)
    assert_same_weights(CPC.from_pretrained("tiny"), model)
    path = fetch_pretrained("tiny")
    assert sorted(p.name for p in path.parent.iterdir()) == [CONFIG_FILE, "epoch_1.pt"]
    shutil.rmtree(root)  # Cached: no download
    assert fetch_pretrained("tiny") == path


@pytest.mark.parametrize("corrupted", ["epoch_1.pt", CONFIG_FILE])
def test_fetch_checksum_mismatch(
    http_root: tuple[str, Path], tiny_config: CPCConfig, monkeypatch: pytest.MonkeyPatch, corrupted: str
) -> None:
    url, root = http_root
    save_run(root, tiny_config)
    sidecars = {CONFIG_FILE: sha256(root / CONFIG_FILE)}
    entry = Pretrained(f"{url}/epoch_1.pt", "test", sha256=sha256(root / "epoch_1.pt"), sidecars=sidecars)
    monkeypatch.setitem(PRETRAINED, "tiny", entry)
    with (root / corrupted).open("ab") as file:
        file.write(b" ")
    with pytest.raises(RuntimeError, match="invalid hash value"):
        fetch_pretrained("tiny")


def write_archive(path: Path, files: dict[str, Path]) -> None:
    """Write `files` (path in the archive -> local file) as a zip or a gzipped tar, depending on `path`."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as archive:
            for name, file in files.items():
                archive.write(file, name)
    else:
        with tarfile.open(path, "w:gz") as archive:
            for name, file in files.items():
                archive.add(file, f"./{name}")  # As in the ZeroSpeech 2021 archive


@pytest.mark.parametrize("suffix", [".zip", ".tar.gz"])
def test_fetch_archive(
    http_root: tuple[str, Path],
    tiny_config: CPCConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    url, root = http_root
    models = {name: save_run(tmp_path / name, tiny_config, seed=seed) for seed, name in enumerate(["a", "b"])}
    archive = root / f"models{suffix}"
    files = {
        f"models/{name}/{file}": tmp_path / name / file for name in models for file in ("epoch_1.pt", CONFIG_FILE)
    }
    write_archive(archive, files | {"models/a/unrelated.txt": tmp_path / "a" / CONFIG_FILE})
    for name in models:
        entry = Pretrained(f"{url}/{archive.name}", "test", sha256=sha256(archive), member=f"models/{name}/epoch_1.pt")
        monkeypatch.setitem(PRETRAINED, name, entry)

    assert_same_weights(CPC.from_pretrained("a"), models["a"])
    archive.unlink()  # The second checkpoint was extracted with the first one: no download
    assert_same_weights(CPC.from_pretrained("b"), models["b"])
    for name in models:
        assert sorted(p.name for p in fetch_pretrained(name).parent.iterdir()) == [CONFIG_FILE, "epoch_1.pt"]


def test_fetch_archive_missing_member(
    http_root: tuple[str, Path], tiny_config: CPCConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, root = http_root
    save_run(tmp_path / "run", tiny_config)
    write_archive(root / "models.zip", {"run/epoch_1.pt": tmp_path / "run" / "epoch_1.pt"})
    entry = Pretrained(f"{url}/models.zip", "test", sha256=sha256(root / "models.zip"), member="run/epoch_2.pt")
    monkeypatch.setitem(PRETRAINED, "tiny", entry)
    with pytest.raises(FileNotFoundError, match=r"run/epoch_2\.pt"):
        fetch_pretrained("tiny")


@pytest.fixture
def ipl_root(http_root: tuple[str, Path], monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Directory served as the root of the `ipl:` models, with their index (as on the Hugging Face repository)."""
    url, root = http_root
    monkeypatch.setattr(registry, "_IPL_URL", f"{url}/repo/")
    (root / "repo").mkdir()
    monkeypatch.setattr(registry, "_IPL_INDEX", root / "repo" / "index.jsonl.zst")
    yield root / "repo"
    registry._ipl_models.cache_clear()  # ruff: ignore[private-member-access]


def save_ipl_runs(root: Path, cfg: CPCConfig, names: list[str]) -> dict[str, CPC]:
    """Save CPC3 checkpoints in `root / name` and their index, as in the `ipl:` repository. Return them loaded."""
    models, rows = {}, []
    for seed, name in enumerate(names):
        args = cpc3_args(cfg)
        torch.manual_seed(seed)
        path = save_cpc3_checkpoint(root / name, *build_cpc3(args), args, epoch=seed)
        models[f"ipl:{name}"] = CPC.from_pretrained(path)
        args_sha256 = sha256(path.parent / CPC3_ARGS_FILE)
        rows.append(
            {
                "name": name,
                "path": path.relative_to(root).as_posix(),
                "sha256": sha256(path),
                "args_sha256": args_sha256,
            }
        )
    pl.DataFrame(rows).write_ndjson(root / "index.jsonl.zst", compression="zstd")
    registry._ipl_models.cache_clear()  # ruff: ignore[private-member-access]
    return models


def test_ipl(ipl_root: Path, tiny_config: CPCConfig) -> None:
    models = save_ipl_runs(ipl_root, tiny_config, ["eng/s000", "jpn/s000"])
    assert list_pretrained("ipl:eng/*").keys() == {"ipl:eng/s000"}
    assert not any(name.startswith("ipl:") for name in list_pretrained())  # Listed on demand
    for name, model in models.items():
        assert_same_weights(CPC.from_pretrained(name), model)
    path = fetch_pretrained("ipl:eng/s000")
    assert sorted(p.name for p in path.parent.iterdir()) == ["checkpoint_0.pt", CPC3_ARGS_FILE]
    with pytest.raises(KeyError, match="Unknown pretrained model"):
        fetch_pretrained("ipl:fr/s000")


def test_cli_download(
    ipl_root: Path, tiny_config: CPCConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    save_ipl_runs(ipl_root, tiny_config, ["eng/a", "eng/b", "jpn/a"])
    capsys.readouterr()  # CPC3 prints when building the checkpoints
    monkeypatch.setattr(sys, "argv", ["minicpc", "download", "ipl:eng/*", "ipl:jpn/a", "ipl:eng/a"])
    main()
    names = [line.split("\t")[0] for line in capsys.readouterr().out.splitlines()]
    assert names == ["ipl:eng/a", "ipl:eng/b", "ipl:jpn/a"]
    monkeypatch.setattr(sys, "argv", ["minicpc", "download", "ipl:fr/*"])
    with pytest.raises(SystemExit):
        main()
