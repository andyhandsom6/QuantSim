"""Generate the public, blinded MD&A tasks for one frozen random sample."""

import argparse
import collections
import hashlib
import json
import random
import sqlite3
from pathlib import Path

YEARS = (2022, 2023, 2024, 2025)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        pool = db.execute("""
            SELECT stock_code FROM annual_mda
            WHERE fiscal_year BETWEEN 2022 AND 2025
            GROUP BY stock_code HAVING count(*) = 4 ORDER BY stock_code
        """).fetchall()
        if len(pool) != 498:
            raise ValueError(f"Unexpected eligible sample of {len(pool)} companies")
        codes = random.Random(args.seed).sample([item[0] for item in pool], 10)
        companies = []
        for code in codes:
            name, = db.execute("SELECT initial_name FROM company WHERE stock_code = ?", (code,)).fetchone()
            reports = {}
            for year, url, heading, raw, digest in db.execute("""
                SELECT fiscal_year, source_pdf_url, mda_heading, mda_text, mda_text_sha256
                FROM annual_mda WHERE stock_code = ? ORDER BY fiscal_year
            """, (code,)):
                if hashlib.sha256(raw.encode()).hexdigest() != digest:
                    raise ValueError(f"Source hash mismatch for {code} / {year}")
                pages = db.execute("""
                    SELECT pdf_page, start_offset, end_offset FROM mda_page
                    WHERE stock_code = ? AND fiscal_year = ? ORDER BY pdf_page
                """, (code, year)).fetchall()
                body = [[page, raw[start:end].strip()] for page, start, end in pages if raw[start:end].strip()]
                if not body or any(not 0 <= start <= end <= len(raw) for _, start, end in pages):
                    raise ValueError(f"Invalid page boundaries for {code} / {year}")
                recovered = collections.Counter(c for _, chunk in body for c in chunk if not c.isspace())
                if recovered != collections.Counter(c for c in raw if not c.isspace()):
                    raise ValueError(f"Page text did not reproduce the source corpus for {code} / {year}")
                reports[str(year)] = {"url": url, "heading": heading, "pages": body}
            if set(reports) != {str(year) for year in YEARS}:
                raise ValueError(f"Incomplete reports for {code}")
            write_json(args.output / f"{code}.json", reports)
            companies.append({"code": code, "name": name})
    batch = hashlib.sha256((",".join(codes) + ":2022-2025").encode()).hexdigest()[:12]
    write_json(args.output / "manifest.json", {
        "batch": batch, "seed": args.seed, "eligible": len(pool),
        "years": YEARS, "companies": companies,
    })
    print(f"Sample {batch}: {len(companies)} companies / {len(companies) * len(YEARS)} reports")


if __name__ == "__main__":
    main()
