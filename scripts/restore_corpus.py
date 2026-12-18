"""Download or unpack the published MD&A SQLite corpus."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(manifest, output, archive=None):
    if output.exists():
        if sha256(output) != manifest["sqlite_sha256"]:
            raise ValueError(f"An existing database has a different checksum: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        if archive is None:
            archive = work / manifest["asset"]
            url = f"https://github.com/{manifest['repository']}/releases/download/{manifest['release']}/{manifest['asset']}"
            subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--output", str(archive), url], check=True)
        if sha256(archive) != manifest["archive_sha256"]:
            raise ValueError("The compressed corpus checksum differs from data/corpus.json")
        database = work / output.name
        subprocess.run(["zstd", "-d", "-q", str(archive), "-o", str(database)], check=True)
        if sha256(database) != manifest["sqlite_sha256"]:
            raise ValueError("The SQLite checksum differs from data/corpus.json")
        database.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "CSI2000-MDA-2022-2025.sqlite3")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data" / "corpus.json").read_text())
    restore(manifest, args.output, args.archive)
