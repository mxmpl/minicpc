"""End-to-end training, resuming, feature extraction and command line on a tiny synthetic corpus (CPU)."""

import dataclasses
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any

import orjson
import pytest
import torch
from conftest import TINY, MakeCorpus

import minicpc.__main__
import minicpc.train
from minicpc.__main__ import main
from minicpc.config import Config, CPCConfig
from minicpc.features import extract_features
from minicpc.model import CONFIG_FILE, CPC
from minicpc.train import CHECKPOINT_FILE, train

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Train and extract on CPU even if a GPU is available: bitwise determinism is only expected on CPU.
    CUDA training is covered by `test_speed.py`."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


SPEAKERS = {"a": [6 * 3200, 5 * 3200 + 100], "b": [7 * 3200 + 1234], "c": [4 * 3200 + 1000, 3 * 3200]}


@pytest.fixture
def cfg(tmp_path: Path, make_corpus: MakeCorpus) -> Config:
    return Config(
        run_dir=str(tmp_path / "run"),
        train_manifest=str(make_corpus(SPEAKERS, name="train.csv")),
        val_manifest=str(make_corpus({"v": [8 * 3200]}, name="val.csv")),
        model=TINY,
        num_negatives=8,
        batch_size=2,
        group_size=2,
        num_epochs=3,
        lr_warmup_epochs=2,
        augment_past=False,
        num_workers=0,
        log_interval_steps=1,
        save_interval_steps=3,
        val_interval_epochs=1,
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [orjson.loads(line) for line in path.read_bytes().splitlines()]


def assert_same_state_dicts(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> None:
    assert a.keys() == b.keys()
    for key, value in a.items():
        assert torch.equal(value, b[key]), key


def test_train(cfg: Config) -> None:
    train(cfg)
    run = Path(cfg.run_dir)
    assert Config.from_dict(json.loads((run / CONFIG_FILE).read_text(encoding="utf-8"))) == cfg
    assert {path.name for path in run.iterdir()} == {
        CONFIG_FILE,
        CHECKPOINT_FILE,
        "train.jsonl",
        "val.jsonl",
        *(f"epoch_{n}.pt" for n in range(1, cfg.num_epochs + 1)),
    }

    logs = read_jsonl(run / "train.jsonl")
    assert [log["step"] for log in logs] == list(range(1, len(logs) + 1))
    expected_keys = {"step", "epoch", "lr", "loss", "acc", "grad_norm", "params_norm"}
    expected_keys |= {f"{name}_{k}" for name in ("loss", "acc") for k in range(cfg.model.num_predictions)}
    assert all(log.keys() == expected_keys for log in logs)
    assert all(log["lr"] == cfg.learning_rate * min(1, (log["epoch"] + 1) / cfg.lr_warmup_epochs) for log in logs)
    assert all(0 <= log["acc"] <= 1 and log["loss"] > 0 for log in logs)

    val_logs = read_jsonl(run / "val.jsonl")
    assert [log["epoch"] for log in val_logs] == list(range(1, cfg.num_epochs + 1))
    assert [log["step"] for log in val_logs][-1] == logs[-1]["step"]

    checkpoint = torch.load(run / CHECKPOINT_FILE, weights_only=True)
    assert (checkpoint["epoch"], checkpoint["step"], checkpoint["batch_index"]) == (cfg.num_epochs, len(logs), 0)
    final = torch.load(run / f"epoch_{cfg.num_epochs}.pt", weights_only=True)
    assert_same_state_dicts(final, checkpoint["model"])

    model = CPC.from_pretrained(run / f"epoch_{cfg.num_epochs}.pt")
    assert model.cfg == cfg.model
    assert_same_state_dicts(model.state_dict(), final)
    assert_same_state_dicts(CPC.from_pretrained(run / CHECKPOINT_FILE).state_dict(), final)


@pytest.mark.parametrize("precision", ["auto", "fp16"])
def test_saved_config(cfg: Config, precision: str) -> None:
    """config.json round trip."""
    cfg = dataclasses.replace(cfg, num_epochs=1, precision=precision, compile=False)
    train(cfg)
    assert Config.from_dict(json.loads((Path(cfg.run_dir) / CONFIG_FILE).read_text(encoding="utf-8"))) == cfg


def test_val_interval(cfg: Config) -> None:
    """Validation every `val_interval_epochs` epochs, and always after the last one."""
    train(dataclasses.replace(cfg, num_epochs=5, val_interval_epochs=2))
    assert [log["epoch"] for log in read_jsonl(Path(cfg.run_dir) / "val.jsonl")] == [2, 4, 5]


def test_epochs_have_different_offsets(cfg: Config) -> None:
    """Random offset per epoch: the number of batches varies (deterministically) between epochs."""
    train(dataclasses.replace(cfg, num_epochs=4))
    steps = [log["step"] for log in read_jsonl(Path(cfg.run_dir) / "val.jsonl")]
    assert len({b - a for a, b in zip([0, *steps], steps, strict=False)}) > 1


def test_validation_is_deterministic(cfg: Config) -> None:
    """Same negatives at each evaluation: without learning, validation metrics do not change."""
    train(dataclasses.replace(cfg, learning_rate=0.0))
    val_logs = read_jsonl(Path(cfg.run_dir) / "val.jsonl")
    assert all(log["loss"] == val_logs[0]["loss"] and log["acc"] == val_logs[0]["acc"] for log in val_logs)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="needs CUDA (the CPU-only profiler segfaults with torch 2.11)",
)
def test_profiler(cfg: Config) -> None:
    """`profile_at_step`: a Chrome trace of a few steps, once."""
    train(dataclasses.replace(cfg, profile_at_step=2))
    files = sorted(path.name for path in (Path(cfg.run_dir) / "profile").iterdir())
    step = 2 + 1 + 5  # Skipped, warmup, active
    assert files == [f"step_{step}.json"]
    assert orjson.loads((Path(cfg.run_dir) / "profile" / f"step_{step}.json").read_bytes())["traceEvents"]


def test_no_profiler_after_profile_step(cfg: Config) -> None:
    """Resuming after `profile_at_step` does not profile again."""
    train(dataclasses.replace(cfg, num_epochs=1))
    train(dataclasses.replace(cfg, num_epochs=2, profile_at_step=1))
    assert not (Path(cfg.run_dir) / "profile").exists()


class InterruptedOnCrashError(Exception):
    pass


@pytest.mark.usefixtures("single_thread")
@pytest.mark.parametrize("interrupt_step", [5, 8, 13, 19])
def test_resume_is_bitwise_identical(
    cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt_step: int
) -> None:
    """Crash at `interrupt_step` (after the work since the last checkpoint), then resume: same final state as
    an uninterrupted run (model, optimizer, scheduler, RNGs, validation metrics)."""
    train(cfg)
    reference = torch.load(Path(cfg.run_dir) / CHECKPOINT_FILE, weights_only=True)
    reference_val = read_jsonl(Path(cfg.run_dir) / "val.jsonl")

    resumed_cfg = dataclasses.replace(cfg, run_dir=str(tmp_path / "resumed"))
    write_jsonl = minicpc.train.write_jsonl

    def crash(file: Any, infos: dict[str, Any]) -> None:
        write_jsonl(file, infos)
        if infos["step"] == interrupt_step and "lr" in infos:
            raise InterruptedOnCrashError

    with monkeypatch.context() as patch:  # Not `monkeypatch.undo()`, which would also undo `cpu_only`
        patch.setattr(minicpc.train, "write_jsonl", crash)
        with pytest.raises(InterruptedOnCrashError):
            train(resumed_cfg)
    train(resumed_cfg)

    resumed = torch.load(Path(resumed_cfg.run_dir) / CHECKPOINT_FILE, weights_only=True)
    assert (resumed["epoch"], resumed["step"]) == (reference["epoch"], reference["step"])
    assert_same_state_dicts(resumed["model"], reference["model"])
    assert len(resumed["rng"]) == len(reference["rng"]) == 1
    assert torch.equal(resumed["rng"][0]["generator"], reference["rng"][0]["generator"])
    assert torch.equal(resumed["rng"][0]["cpu"], reference["rng"][0]["cpu"])
    assert resumed["scheduler"] == reference["scheduler"]
    assert str(resumed["optimizer"]) == str(reference["optimizer"])
    for a, b in zip(resumed["optimizer"]["state"].values(), reference["optimizer"]["state"].values(), strict=True):
        assert_same_state_dicts(a, b)
    # Epochs completed before the crash are not evaluated again
    resumed_val = read_jsonl(Path(resumed_cfg.run_dir) / "val.jsonl")
    assert resumed_val == reference_val


def ddp_worker(rank: int, world_size: int, port: int, cfg: Config) -> None:
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    torch.set_num_threads(1)
    train(cfg)


def train_ddp(cfg: Config, world_size: int = 2) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(ddp_worker, args=(world_size, port, cfg), nprocs=world_size)


def test_ddp(cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two processes on CPU (gloo), one group of 2 windows each. Process 0 alone writes the run directory, the
    checkpoint has the RNG states of both processes, and resuming gives the same run as an uninterrupted one."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # Inherited by the spawned processes
    cfg = dataclasses.replace(cfg, batch_size=4, num_epochs=2)
    train_ddp(cfg)
    assert {path.name for path in Path(cfg.run_dir).iterdir()} == {
        CONFIG_FILE,
        CHECKPOINT_FILE,
        "train.jsonl",
        "val.jsonl",
        "epoch_1.pt",
        "epoch_2.pt",
    }
    logs = read_jsonl(Path(cfg.run_dir) / "train.jsonl")
    assert [log["step"] for log in logs] == list(range(1, len(logs) + 1))  # Written once
    assert [log["epoch"] for log in read_jsonl(Path(cfg.run_dir) / "val.jsonl")] == [1, 2]
    checkpoint = torch.load(Path(cfg.run_dir) / CHECKPOINT_FILE, weights_only=True)
    assert len(checkpoint["rng"]) == 2
    assert not torch.equal(checkpoint["rng"][0]["generator"], checkpoint["rng"][1]["generator"])

    resumed_cfg = dataclasses.replace(cfg, run_dir=str(tmp_path / "resumed"), num_epochs=1)
    train_ddp(resumed_cfg)
    train_ddp(dataclasses.replace(resumed_cfg, num_epochs=2))
    resumed = torch.load(Path(resumed_cfg.run_dir) / CHECKPOINT_FILE, weights_only=True)
    assert_same_state_dicts(resumed["model"], checkpoint["model"])
    assert read_jsonl(Path(resumed_cfg.run_dir) / "val.jsonl") == read_jsonl(Path(cfg.run_dir) / "val.jsonl")
    with pytest.raises(ValueError, match="saved with 2 processes, resuming with 1"):
        train(dataclasses.replace(resumed_cfg, num_epochs=3))


def test_extract_features(tmp_path: Path, make_corpus: MakeCorpus) -> None:
    model = CPC(TINY).eval()
    run = tmp_path / "model"
    run.mkdir()
    torch.save(model.state_dict(), run / "epoch_1.pt")
    (run / CONFIG_FILE).write_text(json.dumps(dataclasses.asdict(TINY)), encoding="utf-8")
    manifest = make_corpus({"spk": [16000, 8000]}, name="extract.csv")
    output = tmp_path / "features"
    extract_features(str(run / "epoch_1.pt"), str(manifest), str(output))
    from minicpc.data import load_audio, read_manifest

    assert sorted(p.name for p in output.iterdir()) == sorted(str(k) for k in range(TINY.num_lstm_layers + 1))
    for file in read_manifest(manifest):
        with torch.no_grad():
            expected = model.extract_features(load_audio(file["path"]).unsqueeze(0))
        for k, layer in enumerate(expected):
            features = torch.load(output / str(k) / f"{file['fileid']}.pt", weights_only=True)
            assert features.shape == (file["num_samples"] // 160, TINY.hidden_size)
            torch.testing.assert_close(features, layer.squeeze(0))


def test_extract_features_nested_ids(tmp_path: Path, make_corpus: MakeCorpus) -> None:
    run = tmp_path / "model"
    run.mkdir()
    torch.save(CPC(TINY).state_dict(), run / "epoch_1.pt")
    (run / CONFIG_FILE).write_text(json.dumps(dataclasses.asdict(TINY)), encoding="utf-8")
    manifest = make_corpus({"spk": [4000]}, name="extract.csv")
    lines = manifest.read_text(encoding="utf-8").splitlines()
    manifest.write_text("\n".join([lines[0], "sub/dir/" + lines[1]]) + "\n", encoding="utf-8")
    extract_features(str(run / "epoch_1.pt"), str(manifest), str(tmp_path / "features"))
    assert (tmp_path / "features" / "0" / "sub" / "dir" / "spk-0.pt").is_file()


# Command line


def run_main(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["minicpc", *args])
    main()


def test_cli_train(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(minicpc.__main__, "train", calls.append)
    config = tmp_path / "cpc.toml"
    config.write_text('run_dir = "w"\ntrain_manifest = "t.csv"\nval_manifest = "v.csv"\n', encoding="utf-8")
    run_main(monkeypatch, "train", str(config))
    assert calls == [Config(run_dir="w", train_manifest="t.csv", val_manifest="v.csv", model=CPCConfig())]


def test_cli_extract(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(minicpc.__main__, "extract_features", lambda *args: calls.append(args))
    run_main(monkeypatch, "extract", "model.pt", "manifest.csv", "out")
    assert calls == [("model.pt", "manifest.csv", "out")]


def test_cli_help(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    run_main(monkeypatch)
    assert "usage: minicpc" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="0"):
        run_main(monkeypatch, "--version")
