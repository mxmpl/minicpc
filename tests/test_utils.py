import io
import json
from pathlib import Path

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from minicpc.utils import (
    AverageMeters,
    is_url,
    read_sibling_json,
    save_atomic,
    write_jsonl,
)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("https://example.com/a.pt", True),
        ("http://example.com/a.pt", True),
        ("/local/a.pt", False),
        ("a.pt", False),
        ("file:///a.pt", False),
        (Path("/a/b.pt"), False),
    ],
)
def test_is_url(path: str | Path, expected: bool) -> None:
    assert is_url(path) == expected


def test_read_sibling_json(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
    assert read_sibling_json(tmp_path / "model.pt", "config.json") == {"a": 1}
    assert read_sibling_json(tmp_path / "model.pt", "other.json") is None


def test_save_atomic(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    save_atomic({"x": torch.arange(3)}, path)
    save_atomic({"x": torch.arange(4)}, path)
    assert torch.equal(torch.load(path, weights_only=True)["x"], torch.arange(4))
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint.pt"]


def test_write_jsonl() -> None:
    file = io.BytesIO()
    write_jsonl(file, {"step": 1, "loss": 0.5})
    write_jsonl(file, {"step": 2, "loss": 0.25})
    write_jsonl(file, {"step": 3, "loss": float("nan")})
    assert [json.loads(line) for line in file.getvalue().splitlines()] == [
        {"step": 1, "loss": 0.5},
        {"step": 2, "loss": 0.25},
        {"step": 3, "loss": None},  # NaN is not valid JSON
    ]


@given(values=st.lists(st.floats(-1e3, 1e3), min_size=1, max_size=20))
def test_average_meters(values: list[float]) -> None:
    meters = AverageMeters(["a"], device=torch.device("cpu"), dtype=torch.float64)
    for value in values:
        meters.update(a=torch.tensor(value, dtype=torch.float64), b=torch.tensor(2 * value, dtype=torch.float64))
    result = meters.pop()
    assert result.keys() == {"a", "b"}  # Unknown names get a new meter
    assert result["a"] == pytest.approx(sum(values) / len(values), abs=1e-9)
    assert result["b"] == pytest.approx(2 * sum(values) / len(values), abs=1e-9)
    meters.update(a=torch.tensor(1.0, dtype=torch.float64))
    assert meters["a"].pop() == pytest.approx(1.0)  # pop resets


def test_average_meter_weighted() -> None:
    meters = AverageMeters(["a"], device=torch.device("cpu"))
    meters["a"].update(torch.tensor(1.0), n=3)
    meters["a"].update(torch.tensor(5.0), n=1)
    assert meters["a"].pop() == pytest.approx(2.0)
