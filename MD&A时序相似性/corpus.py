"""Read the fixed A500 cohort and normalize a shared input for all methods."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
from html import unescape
import json
import re
import sqlite3
import unicodedata

FISCAL_YEARS = (2022, 2023, 2024, 2025)
EXPECTED = {2023: 499, 2024: 500, 2025: 499}
NUMBER_LINE = re.compile(r"[\d\s.,%‰/()+－+\-—￥¥±≤≥:~]+")
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff\ue000-\uf8ff]")
SPACE = re.compile(r"\s+")
WINDOW = re.compile(r"(?<!\d)\.|\.(?!\d)|[!?。！？;；\n]+")
FEATURE = re.compile(r"[a-z]+|[\u3400-\u9fff]|[+-]?\d+(?:[,\.]\d+)*[%‰]?")
WORD = re.compile(r"[\u3400-\u9fffa-z0-9]")
CJK = re.compile(r"[\u3400-\u9fff]")
TABLE_DIVIDER = re.compile(r"\|(?:[ :\-]*\|)+")
HEADING_MARKER = re.compile(r"^ {0,3}#{1,6}\s+", re.M)
PICTURE_MARKER = re.compile(r"<!-- (?:Start|End) of picture text -->")
LINE_BREAK = re.compile(r"<br\s*/?>", re.I)


@dataclass(frozen=True)
class Document:
    code: str
    name: str
    year: int
    date: str
    url: str
    text_sha256: str
    clean_sha256: str
    cjk_count: int
    extraction: str
    ocr_pages: int
    heading: str
    first_page: int
    last_page: int
    text: str


def normalize(text):
    """Strip PDF control glyphs and isolated numerical rows. Preserve narrative numbers."""
    return normalize_pages(text.split("\n\n"))


def normalize_pages(pages):
    output = []
    for page in pages:
        lines = []
        for line in page.splitlines():
            line = SPACE.sub(" ", CONTROL.sub("", unicodedata.normalize("NFKC", line))).strip().casefold()
            if line and not NUMBER_LINE.fullmatch(line):
                lines.append(line)
        if lines:
            output.append(" ".join(lines))
    return "\n".join(output)


def markdown_to_text(markdown):
    """Discard rendering syntax and retain headings, prose and table cells in reading order."""
    markdown = PICTURE_MARKER.sub("", markdown)
    markdown = HEADING_MARKER.sub("", markdown).replace("**", "")
    lines = []
    for line in markdown.splitlines():
        line = line.strip()
        if TABLE_DIVIDER.fullmatch(line):
            continue
        if line.startswith("|") and line.endswith("|"):
            line = " ".join(cell.strip() for cell in line.split("|")[1:-1])
        lines.append(unescape(LINE_BREAK.sub(" ", line)))
    return "\n".join(lines)


def file_hash(file):
    with Path(file).open("rb") as nested:
        return hashlib.file_digest(nested, "sha256").hexdigest()


def model_hashes(model_dir):
    model_dir = Path(model_dir)
    names = ("config.json", "model.safetensors", "tokenizer.json")
    return {name: file_hash(model_dir / name) for name in names}


def encoder_signature(model_dir, dtype):
    return hashlib.sha256(json.dumps(model_hashes(model_dir) | {"dtype": dtype, "implementation": "bert_cls_mlx_fused_v1"},
                                        sort_keys=True).encode()).hexdigest()


def attach_layout(connection, path, layout_path):
    connection.execute("ATTACH DATABASE ? AS layout", (Path(layout_path).resolve().as_uri() + "?mode=ro",))
    source_sha = connection.execute("SELECT value FROM layout.metadata WHERE key='source_sha256'").fetchone()
    if source_sha != (file_hash(path),):
        raise ValueError("The layout database references a different original corpus")
    invalid = connection.execute("""
        SELECT a.stock_code, a.fiscal_year FROM annual_mda a
        LEFT JOIN layout.reports r USING (stock_code,fiscal_year)
        WHERE r.stock_code IS NULL OR r.source_pdf_sha256 != a.source_pdf_sha256
            OR r.first_pdf_page != a.pdf_start_page OR r.last_pdf_page != a.pdf_end_page
            OR r.pdf_verified != 1 OR r.status NOT IN ('processed','legacy_only')
        LIMIT 1
    """).fetchone()
    if invalid or connection.execute("SELECT count(*) FROM layout.reports").fetchone() != (1998,):
        raise ValueError(f"Invalid layout report coverage: {invalid}")


def read_layout_document(connection, row):
    code, name, year, date, url = row[:5]
    heading, first_page, last_page = row[9:12]
    pages = connection.execute("""
        SELECT pdf_page,markdown,output_method FROM layout.pages
        WHERE stock_code=? AND fiscal_year=? ORDER BY pdf_page
    """, (code, year)).fetchall()
    if [p[0] for p in pages] != list(range(first_page, last_page + 1)):
        raise ValueError(f"Invalid layout page coverage: {code} {year}")
    original = "\n\n".join(markdown for _, markdown, _ in pages)
    plain_pages = [markdown_to_text(md) if method == "layout" else md for _, md, method in pages]
    cleaned = normalize_pages(plain_pages)
    extraction = "layout_markdown_v2" if any(method == "layout" for _, _, method in pages) else "legacy_only_v2"
    ocr_pages = sum(method == "legacy_ocr" for _, _, method in pages)
    return Document(code, name, year, date, url, hashlib.sha256(original.encode()).hexdigest(),
                    hashlib.sha256(cleaned.encode()).hexdigest(), sum(len(CJK.findall(p)) for p in plain_pages),
                    extraction, ocr_pages, heading, first_page, last_page, cleaned)


def load_database(path, layout_path=None):
    query = """
    WITH ocr AS (
        SELECT stock_code, fiscal_year, count(*) AS pages
        FROM mda_page WHERE text_method IN ('ocr','pdf_text+ocr') GROUP BY stock_code,fiscal_year
    )
    SELECT m.stock_code,c.initial_name,m.fiscal_year,m.disclosure_date,m.source_pdf_url,m.mda_text_sha256,
           m.cjk_character_count,m.extraction_method,coalesce(o.pages,0),m.mda_heading,
           m.pdf_start_page,m.pdf_end_page,m.mda_text
    FROM annual_mda m JOIN company c USING(stock_code)
    LEFT JOIN ocr o USING(stock_code,fiscal_year)
    WHERE m.fiscal_year BETWEEN 2022 AND 2025 ORDER BY m.stock_code,m.fiscal_year
    """
    docs = []
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        if layout_path is not None:
            attach_layout(connection, path, layout_path)
        coverage = dict(connection.execute("SELECT fiscal_year,count(*) FROM mda_annual_pairs GROUP BY fiscal_year"))
        if coverage != EXPECTED:
            raise ValueError(f"Unexpected original dataset coverage: {coverage}")
        for row in connection.execute(query):
            text = row[-1]
            if hashlib.sha256(text.encode()).hexdigest() != row[5]:
                raise ValueError(f"Source text failed SHA-256 check: {row[:3]}")
            if layout_path is None:
                cleaned = normalize(text)
                clean_sha = hashlib.sha256(cleaned.encode()).hexdigest()
                doc = Document(*row[:6], clean_sha, *row[6:-1], cleaned)
            else:
                doc = read_layout_document(connection, row)
            if len(doc.text) < 1000:
                raise ValueError(f"Unexpectedly short normalized document: {row[:3]}")
            docs.append(doc)
        absences = connection.execute("SELECT stock_code,fiscal_year,reason,source_url FROM report_absence ORDER BY fiscal_year").fetchall()
    if len(docs) != 1998 or len({(d.code, d.year) for d in docs}) != 1998:
        raise ValueError("Expected exactly 1,998 distinct source documents")
    return docs, absences
