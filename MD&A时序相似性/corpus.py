"""Read the fixed A500 cohort and normalize a shared input for all methods."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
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
    output = []
    for page in text.split("\n\n"):
        lines = []
        for line in page.splitlines():
            line = SPACE.sub(" ", CONTROL.sub("", unicodedata.normalize("NFKC", line))).strip().casefold()
            if line and not NUMBER_LINE.fullmatch(line):
                lines.append(line)
        if lines:
            output.append(" ".join(lines))
    return "\n".join(output)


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


def load_database(path):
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
        coverage = dict(connection.execute("SELECT fiscal_year,count(*) FROM mda_annual_pairs GROUP BY fiscal_year"))
        if coverage != EXPECTED:
            raise ValueError(f"Unexpected original dataset coverage: {coverage}")
        for row in connection.execute(query):
            text = row[-1]
            if hashlib.sha256(text.encode()).hexdigest() != row[5]:
                raise ValueError(f"Source text failed SHA-256 check: {row[:3]}")
            cleaned = normalize(text)
            if not cleaned or len(cleaned) < 1000:
                raise ValueError(f"Unexpectedly short normalized document: {row[:3]}")
            clean_sha = hashlib.sha256(cleaned.encode()).hexdigest()
            docs.append(Document(*row[:6], clean_sha, *row[6:-1], cleaned))
        absences = connection.execute("SELECT stock_code,fiscal_year,reason,source_url FROM report_absence ORDER BY fiscal_year").fetchall()
    if len(docs) != 1998 or len({(d.code, d.year) for d in docs}) != 1998:
        raise ValueError("Expected exactly 1,998 distinct source documents")
    return docs, absences
