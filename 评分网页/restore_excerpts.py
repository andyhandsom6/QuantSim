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
    parser.add_argument("--previews", action="store_true")
    args = parser.parse_args()
    expected = json.loads(args.manifest.read_text(encoding="utf-8"))
    count = 1309 if args.previews else 40
    pattern = r"[0-9]{6}-202[2-5]-[1-9][0-9]{0,2}\.webp" if args.previews else r"[0-9]{6}-202[2-5]\.pdf"
    if len(expected) != count or any(not re.fullmatch(pattern, name) for name in expected):
        raise ValueError("Invalid reader asset manifest")
    args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("The archive must contain the 40 PDFs named in the manifest")
        for name, info in expected.items():
            if archive.getinfo(name).file_size != info["bytes"]:
                raise ValueError(f"Incorrect asset size: {name}")
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != info["sha256"]:
                raise ValueError(f"Incorrect asset hash: {name}")
            (args.output / name).write_bytes(raw)
    print(f"Verified and restored {len(expected)} reader files.")


if __name__ == "__main__":
    main()
