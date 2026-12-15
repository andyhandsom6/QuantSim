"""Generate readable Markdown per source PDF page for the frozen rating sample."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

import pymupdf
import pymupdf4llm

CJK_GAP = re.compile(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])")


def page_markdown(doc, pages):
    return pymupdf4llm.to_markdown(
        doc, pages=pages, page_chunks=True, use_ocr=False, header=False, footer=False,
        show_progress=False,
    )


def prepare(job):
    code, year, expected_hash, expected_count, first, last, start_y, next_page, next_y, cache, raw_pages = job
    path = cache / f"{code}-{year}.pdf"
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Unexpected PDF hash for {path.name}")
    structured = {}
    with pymupdf.open(path) as doc:
        if len(doc) != expected_count:
            raise ValueError(f"Unexpected PDF page count for {path.name}")
        first_height = round(doc[first - 1].rect.height, 2)
        middle = list(range(first, last - 1))
        if middle:
            for number, item in zip(middle, page_markdown(doc, middle), strict=True):
                structured[number + 1] = item["text"]
        for number in sorted({first, last}):
            height = doc[number-1].rect.height
            top = max(0, start_y - 2) if number == first else 0
            bottom = max(0, height - next_y + 2) if number == next_page else 0
            if top + bottom >= height - 5:
                raise ValueError(f"Invalid MD&A boundary {path.name} page {number}")
            page = doc[number - 1]
            if page.rotation:
                raise ValueError(f"Unexpected rotated MD&A boundary {path.name} page {number}")
            box = page.cropbox
            page.set_cropbox(pymupdf.Rect(box.x0, box.y0 + top, box.x1, box.y1 - bottom))
            structured[number] = page_markdown(doc, [number - 1])[0]["text"]
    merged = []
    fallback = 0
    table_pages = 0
    for page in range(first, last + 1):
        lines = []
        for line in structured[page].splitlines():
            marker = re.fullmatch(r"(\d+)\s*/\s*(\d+)", line.replace("**", "").strip())
            if marker and int(marker.group(2)) == expected_count and abs(int(marker.group(1)) - page) <= 1:
                continue
            lines.append(line)
        markdown = CJK_GAP.sub("", "\n".join(lines)).strip()
        original = raw_pages.get(page, "")
        if original and len(re.findall(r"[\u3400-\u9fff0-9]", markdown)) < max(20, len(re.findall(r"[\u3400-\u9fff0-9]", original)) * .55):
            fallback += 1
            merged.append([page, "", "source"])
        elif markdown:
            table_pages += bool(re.search(r"^\|[:|-]+\|$", markdown, re.M))
            merged.append([page, markdown, "layout"])
    return code, year, {"first": first, "last": last, "startY": start_y, "firstHeight": first_height, "pages": merged}, fallback, table_pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("pdf_cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.sample / "manifest.json").read_text(encoding="utf-8"))
    jobs = []
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for company in manifest["companies"]:
            code = company["code"]
            sample = json.loads((args.sample / f"{code}.json").read_text(encoding="utf-8"))
            reports = db.execute("""
                SELECT stock_code,fiscal_year,source_pdf_sha256,source_pdf_pages,pdf_start_page,
                       pdf_end_page,start_y,next_section_page,next_section_y
                FROM annual_mda WHERE stock_code=? ORDER BY fiscal_year
            """, (code,))
            jobs.extend((*row, args.pdf_cache, dict(sample[str(row[1])]["pages"])) for row in reports)
    total_fallback = total_tables = total_pages = 0
    output = {}
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for code, year, reading, fallback, tables in pool.map(prepare, jobs):
            output.setdefault(code, {})[year] = reading
            total_fallback += fallback
            total_tables += tables
            total_pages += reading["last"] - reading["first"] + 1
            if len(output[code]) == 4:
                (args.output / f"{code}.json").write_text(
                    json.dumps(output[code], ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
                )
            print(f"{code} {year}: {len(reading['pages'])} text pages, {fallback} source-only, {tables} structured table pages", flush=True)
    index = {}
    for code, reports in output.items():
        originals = json.loads((args.sample / f"{code}.json").read_text(encoding="utf-8"))
        index[code] = {str(year): {
            **{key: value for key, value in section.items() if key != "pages"},
            "url": originals[str(year)]["url"],
        } for year, section in reports.items()}
    (args.output / "index.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{len(jobs)} reports, {total_pages} PDF pages, {total_tables} table pages, "
          f"{total_fallback} source-only pages, {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
