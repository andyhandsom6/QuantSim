"""Render verified MD&A excerpts as lightweight, individually loadable page images."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import time

from PIL import Image
import pymupdf


def render(job):
    name, meta, source, output = job
    path = source / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError(f"Invalid input PDF {name}")
    records = {}
    with pymupdf.open(path) as pdf:
        if len(pdf) != meta["last"] - meta["first"] + 1:
            raise ValueError(f"Wrong number of pages {name}")
        for offset, page in enumerate(pdf):
            factor = 1050 / page.rect.width
            pix = page.get_pixmap(matrix=pymupdf.Matrix(factor, factor), alpha=False, annots=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            buffer = io.BytesIO()
            image.save(buffer, format="WEBP", quality=87, method=2)
            data = buffer.getvalue()
            preview = f"{path.stem}-{meta['first']+offset}.webp"
            (output / preview).write_bytes(data)
            records[preview] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    combined = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for pages in pool.map(render, ((name, meta, args.source, args.output) for name, meta in manifest.items())):
            combined.update(pages)
    if len(combined) != sum(item["last"] - item["first"] + 1 for item in manifest.values()):
        raise ValueError("Missing page previews")
    (args.output / "manifest.json").write_text(json.dumps(combined, separators=(",", ":"), sort_keys=True) + "\n")
    print(f"{len(combined)} previews, {sum(d['bytes'] for d in combined.values()) / 1024**2:.2f} MiB, {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
