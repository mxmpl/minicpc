import argparse
import csv
from pathlib import Path

from tqdm import tqdm

from minicpc.data import num_samples

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Small utility to build Librispeech manifest files")
    parser.add_argument("root")
    parser.add_argument("manifest")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    with Path(args.manifest).open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["fileid", "path", "num_samples", "speaker"])
        writer.writeheader()
        for file in tqdm(sorted(root.glob("*/*/*.flac"))):
            speaker = file.parent.parent.name
            row = {"fileid": file.stem, "path": str(file), "num_samples": num_samples(file), "speaker": speaker}
            writer.writerow(row)
