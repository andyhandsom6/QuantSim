"""Copy the original MD&A PDF pages and verify the rendered excerpts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3

import pymupdf


def excerpt(job):
    code, year, first, last, digest, sources, output = job
    name = f"{code}-{year}.pdf"
    source_path = sources / name
    with source_path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected source hash: {name}")
    path = output / name
    with pymupdf.open(source_path) as out:
        out.select(list(range(first-1, last)))
        out.set_toc([])
        out.save(path, garbage=4, deflate=True, use_objstms=1)
    with pymupdf.open(source_path) as source, pymupdf.open(path) as check:
        if len(check) != last-first+1:
            raise ValueError(f"Wrong page count: {name}")
        matrix = pymupdf.Matrix(.48, .48)
        for n in {0, len(check)//2, len(check)-1}:
            a = check[n].get_pixmap(matrix=matrix, annots=False)
            b = source[first-1+n].get_pixmap(matrix=matrix, annots=False)
            if (a.width, a.height, a.samples) != (b.width, b.height, b.samples):
                raise ValueError(f"Visual difference in {name}, page {first+n}")
    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    return name, {"first": first, "last": last, "bytes": path.stat().st_size, "sha256": checksum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("sample_manifest", type=Path)
    parser.add_argument("pdf_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    codes = [row["code"] for row in json.loads(args.sample_manifest.read_text(encoding="utf-8"))["companies"]]
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = [r for code in codes for r in db.execute("""
            SELECT stock_code,fiscal_year,pdf_start_page,pdf_end_page,source_pdf_sha256
            FROM annual_mda WHERE stock_code=? ORDER BY fiscal_year
        """, (code,))]
    with ProcessPoolExecutor(max_workers=5) as pool:
        output = dict(pool.map(excerpt, ((*row, args.pdf_cache, args.output) for row in rows)))
    (args.output / "manifest.json").write_text(json.dumps(output, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("Reports", len(output), "pages", sum(r["last"]-r["first"]+1 for r in output.values()))
    print("Total MiB", round(sum(r["bytes"] for r in output.values())/1024**2, 2))
    print("Largest files", sorted(((r["bytes"],name) for name,r in output.items()), reverse=True)[:7])


if __name__ == "__main__":
    main()
