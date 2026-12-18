"""Normalize the Markdown corpus for the similarity methods."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
from html import unescape
import json
import re
import unicodedata

FISCAL_YEARS = (2022, 2023, 2024, 2025)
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
