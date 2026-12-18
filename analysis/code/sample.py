"""Read the balanced 2022–2025 cohort from the verified CSI 2000 corpus."""

import argparse
import csv
import hashlib
from pathlib import Path
import sqlite3

from corpus import CJK, Document, FISCAL_YEARS, markdown_to_text, normalize_pages

ROOT = Path(__file__).resolve().parents[2]
COMPANIES = ROOT / "data" / "constituents.csv"
DATABASE = ROOT / "data" / "CSI2000-MDA-2022-2025.sqlite3"
CORRECTIONS = ROOT / "analysis" / "inputs" / "corpus_corrections.sqlite3"

BALANCED_CTE = """
WITH balanced AS (
    SELECT stock_code FROM reports
    WHERE status = 'processed' AND fiscal_year BETWEEN 2022 AND 2025
    GROUP BY stock_code HAVING count(*) = 4
)
"""


def cohort(db=DATABASE, constituents=COMPANIES):
    with constituents.open(encoding="utf-8-sig", newline="") as stream:
        names = {row["stock_code"]: row for row in csv.DictReader(stream)}
    if len(names) != 2000 or {row["snapshot"] for row in names.values()} != {"20261216"}:
        raise ValueError("The CSI 2000 constituent file differs from the verified snapshot")
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        codes = [code for code, in connection.execute(BALANCED_CTE + "SELECT stock_code FROM balanced ORDER BY stock_code")]
    return [names[code] for code in codes], [names[code] for code in sorted(names.keys() - set(codes))]


def load_database(db=DATABASE, layout_path=None):
    if layout_path is not None:
        raise ValueError("CSI 2000 Markdown is already in the source database")
    included, excluded = cohort(db)
    names = {row["stock_code"]: row["name"] for row in included}
    docs = []
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        connection.execute("ATTACH DATABASE ? AS reviewed", (CORRECTIONS.as_uri() + "?mode=ro",))
        corrections = {(code, year): (sha, first, last, ocr)
                       for code, year, sha, first, last, ocr in connection.execute(
                           "SELECT stock_code,fiscal_year,pdf_sha256,first_pdf_page,last_pdf_page,ocr_pages FROM reviewed.reports"
                       )}
        query = BALANCED_CTE + """
        SELECT r.stock_code, r.fiscal_year, r.disclosure_date, r.source_url,
               r.first_pdf_page, r.last_pdf_page, r.ocr_pages, r.pdf_sha256
        FROM reports r JOIN balanced USING (stock_code)
        WHERE r.status = 'processed' AND r.fiscal_year BETWEEN 2022 AND 2025
        ORDER BY r.stock_code, r.fiscal_year
        """
        for code, year, date, url, first, last, ocr, sha in connection.execute(query):
            key = code, year
            database = "main"
            if key in corrections:
                reviewed_sha, first, last, ocr = corrections[key]
                if sha != reviewed_sha:
                    raise ValueError(f"Boundary correction references a different PDF: {key}")
                database = "reviewed"
            pages = connection.execute(f"""
                SELECT pdf_page, markdown, output_method FROM {database}.pages
                WHERE stock_code=? AND fiscal_year=? ORDER BY pdf_page
            """, (code, year)).fetchall()
            if [p[0] for p in pages] != list(range(first, last + 1)):
                raise ValueError(f"Noncontiguous source: {code} {year}")
            if ocr != sum(method == "ocr" for _, _, method in pages):
                raise ValueError(f"Source OCR count differs: {code} {year}")
            original = "\n\n".join(markdown for _, markdown, _ in pages)
            plain_pages = [markdown_to_text(md) if method == "layout" else md for _, md, method in pages]
            cleaned = normalize_pages(plain_pages)
            if len(cleaned) < 1000:
                raise ValueError(f"Short normalized document: {code} {year} {len(cleaned)}")
            docs.append(Document(code, names[code], year, date, url,
                                 hashlib.sha256(original.encode()).hexdigest(),
                                 hashlib.sha256(cleaned.encode()).hexdigest(),
                                 sum(len(CJK.findall(p)) for p in plain_pages),
                                 "csi2000_reviewed_ocr" if database == "reviewed" else "csi2000_layout_ocr",
                                 ocr, "", first, last, cleaned))
    if {(doc.code, doc.year) for doc in docs} != {(code, year) for code in names for year in FISCAL_YEARS}:
        raise ValueError("The source did not yield one document per cohort company-year")
    with (ROOT / "data" / "unresolved_reports.csv").open(encoding="utf-8-sig", newline="") as stream:
        absent = [(row["stock_code"], int(row["fiscal_year"]), row["status"], "")
                  for row in csv.DictReader(stream)]
    if set(r[0] for r in absent) != {row["stock_code"] for row in excluded}:
        raise ValueError("The exclusions and unresolved-report manifest disagree")
    return docs, absent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    includes, excludes = cohort()
    args.output.mkdir(exist_ok=True, parents=True)
    for name, rows in (("balanced_companies", includes), ("excluded_companies", excludes)):
        with (args.output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(includes)} four-year companies, {len(excludes)} excluded", flush=True)
