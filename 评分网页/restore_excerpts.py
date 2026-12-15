"""Unpack the rating PDF release asset after verifying every file."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expected = json.loads(args.manifest.read_text(encoding="utf-8"))
    if len(expected) != 40 or any(not re.fullmatch(r"[0-9]{6}-202[2-5]\.pdf", name) for name in expected):
        raise ValueError("Invalid PDF asset manifest")
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("The archive must contain the 40 PDFs named in the manifest")
        for name, info in expected.items():
            if archive.getinfo(name).file_size != info["bytes"]:
                raise ValueError(f"Incorrect PDF file size: {name}")
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != info["sha256"]:
                raise ValueError(f"Incorrect PDF file hash: {name}")
            (args.output / name).write_bytes(raw)
    print(f"Verified and restored {len(expected)} PDFs.")


if __name__ == "__main__":
    main()
