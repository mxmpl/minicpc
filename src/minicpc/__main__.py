import argparse
from importlib.metadata import version

from .config import read_config
from .features import extract_features
from .registry import fetch_pretrained, list_pretrained
from .train import train


def list_models(pattern: str) -> None:
    models = list_pretrained(pattern)
    width = max(map(len, models), default=0)
    for name, entry in models.items():
        source = entry.url if entry.member is None else f"{entry.url} ({entry.member})"
        print(f"{name:<{width}}  {entry.description}\n{'':<{width}}  {source}")
    if pattern == "*":
        print("\nModels of Poli et al. (2025), Modeling the initial state of early phonetic learning in infants:")
        print("python -m minicpc list 'ipl:*'")
    elif not models:
        print(f"No model matches {pattern!r}")


def download_models(patterns: list[str], parser: argparse.ArgumentParser) -> None:
    names = []
    for pattern in patterns:
        if not (models := list_pretrained(pattern)):
            parser.error(f"no model matches {pattern!r} (see `python -m minicpc list`)")
        names += models
    for name in dict.fromkeys(names):
        print(f"{name}\t{fetch_pretrained(name)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal implementation of CPC training")
    parser.add_argument("-V", "--version", action="version", version=version("minicpc"), help="show the version")
    subparsers = parser.add_subparsers(dest="command", help="command to run")
    train_parser = subparsers.add_parser("train", description="Train a CPC model")
    train_parser.add_argument("config", type=str, help="path to the TOML training configuration")
    extract_parser = subparsers.add_parser("extract", description="Extract features with a pretrained CPC model")
    extract_parser.add_argument("model", type=str, help="path, URL or name (see `list`) of the model checkpoint")
    extract_parser.add_argument("manifest", type=str, help="path to the manifest file (CSV or JSONL)")
    extract_parser.add_argument("output", type=str, help="path to the output directory")
    list_parser = subparsers.add_parser("list", description="List the pretrained models")
    list_parser.add_argument("pattern", nargs="?", default="*", help="shell-style pattern, e.g. 'ipl:scratch_eng-*'")
    download_parser = subparsers.add_parser(
        "download", description="Download pretrained models into the torch.hub cache, and print their paths"
    )
    download_parser.add_argument("patterns", nargs="+", help="model names or shell-style patterns (see `list`)")
    args = parser.parse_args()

    if args.command == "train":
        train(read_config(args.config))
    elif args.command == "extract":
        extract_features(args.model, args.manifest, args.output)
    elif args.command == "list":
        list_models(args.pattern)
    elif args.command == "download":
        download_models(args.patterns, download_parser)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
