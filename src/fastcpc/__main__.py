import argparse
from importlib.metadata import version


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CPC fast")
    parser.add_argument("-V", "--version", action="version", version=version("fastcpc"), help="show the version")
    subparsers = parser.add_subparsers(dest="command", help="command to run")
    train_parser = subparsers.add_parser("train", description="Train a CPC model on a single GPU")
    train_parser.add_argument("config", type=str, help="path to the TOML training configuration")
    extract_parser = subparsers.add_parser("extract", description="Extract features with a pretrained CPC model")
    extract_parser.add_argument("model", type=str, help="path, URL or registered name of the model checkpoint")
    extract_parser.add_argument("manifest", type=str, help="path to the manifest file (CSV or JSONL)")
    extract_parser.add_argument("output", type=str, help="path to the output directory")
    subparsers.add_parser("list", description="List the registered pretrained models")

    args = parser.parse_args()

    if args.command == "train":
        from .config import read_config
        from .train import train

        train(read_config(args.config))
    elif args.command == "extract":
        from .features import extract_features

        extract_features(args.model, args.manifest, args.output)
    elif args.command == "list":
        from .registry import PRETRAINED

        width = max(map(len, PRETRAINED))
        for name, entry in PRETRAINED.items():
            print(f"{name:<{width}}  {entry.description}\n{'':<{width}}  {entry.url}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
