from dataclasses import dataclass
from os import PathLike

__all__ = ["PRETRAINED", "Pretrained", "resolve_pretrained"]


@dataclass(frozen=True)
class Pretrained:
    url: str
    description: str


_LIBRILIGHT = "https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints"

PRETRAINED: dict[str, Pretrained] = {
    "librilight-60k": Pretrained(
        f"{_LIBRILIGHT}/60k_epoch4-d0f474de.pt",
        "Libri-light baseline, trained on Libri-light 60k hours (no predictor)",
    ),
    "librilight-6k": Pretrained(
        f"{_LIBRILIGHT}/6k_epoch30-9df0493c.pt",
        "Libri-light baseline, trained on Libri-light 6k hours (no predictor)",
    ),
    "librilight-600h": Pretrained(
        f"{_LIBRILIGHT}/600h-bdd7ced6.pt",
        "Libri-light baseline, trained on Libri-light 600 hours (no predictor)",
    ),
}


def resolve_pretrained(path: str | PathLike) -> str | PathLike:
    """URL of the pretrained checkpoint if `path` is a registered name, else `path` unchanged."""
    return PRETRAINED[path].url if isinstance(path, str) and path in PRETRAINED else path
