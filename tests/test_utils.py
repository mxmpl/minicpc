import io
import json
from pathlib import Path

import orjson
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from fastcpc.utils import (
    AverageMeters,
    NonFiniteError,
    is_url,
    params_norm,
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
    assert [orjson.loads(line) for line in file.getvalue().splitlines()] == [
        {"step": 1, "loss": 0.5},
        {"step": 2, "loss": 0.25},
    ]


@given(
    shapes=st.lists(st.lists(st.integers(1, 5), min_size=1, max_size=3), min_size=1, max_size=5),
    norm_type=st.sampled_from([1.0, 2.0, 3.0]),
    seed=st.integers(0, 2**32 - 1),
)
def test_params_norm(shapes: list[list[int]], norm_type: float, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    params = [torch.randn(shape, generator=generator, dtype=torch.float64) for shape in shapes]
    expected = torch.linalg.vector_norm(torch.cat([p.flatten() for p in params]), norm_type).item()
    assert params_norm(params, norm_type) == pytest.approx(expected, rel=1e-12)
    assert params_norm(params[0], norm_type) == pytest.approx(torch.linalg.vector_norm(params[0], norm_type).item())


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_params_norm_non_finite(value: float) -> None:
    params = [torch.ones(3), torch.tensor([value])]
    with pytest.raises(NonFiniteError):
        params_norm(params, error_if_nonfinite=True)
    params_norm(params)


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
