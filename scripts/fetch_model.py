"""Fetch the frozen Chinese BGE checkpoint used in the published runs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODEL = "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/7999e1d3359715c523056ef9478215996d62a620"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(directory):
    metadata = json.loads((ROOT / "analysis/results/similarity/run_metadata.json").read_text())
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in metadata["model_files_sha256"].items():
        destination = directory / name
        if destination.is_file() and sha256(destination) == digest:
            continue
        temporary = destination.with_suffix(".download")
        try:
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--output", str(temporary),
                            f"{MODEL}/{name}"], check=True)
            if sha256(temporary) != digest:
                raise ValueError(f"Model checksum differs for {name}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    fetch(parser.parse_args().directory)
