"""Read-only reconciliation of the exported scores, source keys and chunk alignments."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from corpus import file_hash
from sample import COMPANIES, CORRECTIONS, load_database

METHODS = ("tfidf_cosine", "shingle5_jaccard", "bge_chunk_cosine")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_close(actual, reference, label, tolerance=1e-10):
    if not math.isclose(actual, reference, abs_tol=tolerance, rel_tol=0):
        raise ValueError(f"{label}: {actual} != {reference}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--database", type=Path, required=True)
    cli.add_argument("--layout-database", type=Path)
    cli.add_argument("--results", type=Path, required=True)
    args = cli.parse_args()
    docs, _ = load_database(args.database, args.layout_database)
    source = {(d.code, d.year): (d.date, d.text_sha256) for d in docs}
    keys = {key for key in source if key[1] > 2022}
    normalized = {(d.code, d.year): d.clean_sha256 for d in docs}
    companies = len(docs) // 4
    manifest = {(r["stock_code"], int(r["fiscal_year"])): r for r in csv_rows(args.results / "document_manifest.csv")}
    assert manifest.keys() == source.keys()
    assert len(manifest) == len(docs) == companies * 4
    for k, (date, sha) in source.items():
        m = manifest[k]
        assert m["disclosure_date"] == date and m["mda_text_sha256"] == sha
        assert m["normalized_text_sha256"] == normalized[k]
        assert int(m["bge_input_tokens"]) == int(m["bge_encoded_tokens"])
        assert int(m["bge_chunks_possible"]) == int(m["bge_chunks_encoded"])
    pairs = {}
    for year in (2023, 2024, 2025):
        rows = csv_rows(args.results / f"similarity_{year-1}-{year}.csv")
        assert len(rows) == companies
        assert all(int(r["common_four_year_sample"]) == 1 for r in rows)
        for r in rows:
            code = r["stock_code"]
            assert len(code) == 6 and code.isdigit()
            assert (code, year) not in pairs
            assert int(r["previous_fiscal_year"]) == year - 1 and int(r["current_fiscal_year"]) == year
            assert r["previous_disclosure_date"] == source[(code, year-1)][0]
            assert r["current_disclosure_date"] == source[(code, year)][0]
            for method in METHODS:
                score = float(r[method])
                assert 0 <= score <= 1
                check_close(float(r[f"change_{method}"]), 1.0 - score, (code, year, method))
                assert 0 < float(r[f"pct_{method}"]) < 1
            check_close(float(r["shingle5_jaccard"]),
                        int(r["shingle5_shared"]) / int(r["shingle5_union"]), (code, year, "Jaccard"))
            pairs[(code, year)] = r
    assert set(pairs) == keys
    reviewed = set()
    with gzip.open(args.results / "semantic_alignment.jsonl.gz", "rt", encoding="utf-8") as alignments:
        for line in alignments:
            item = json.loads(line)
            code, year = item["stock_code"], item["current_fiscal_year"]
            assert (code, year) not in reviewed
            row = pairs[(code, year)]
            previous, current = item["previous_windows"], item["current_windows"]
            for y, chunks, others, direction in (
                (year-1, previous, current, "bge_previous_to_current"),
                (year, current, previous, "bge_current_to_previous"),
            ):
                total = 0
                for start, end, match, sim in chunks:
                    assert start == total and 0 < end - start <= 254 and 0 <= match < len(others)
                    assert 0 <= sim <= 1
                    total = end
                assert total == int(manifest[(code, y)]["bge_encoded_tokens"])
                check_close(float(row[direction]), math.fsum(c[3] for c in chunks) / len(chunks), (code, year, direction), 1e-8)
            check_close(float(row["bge_chunk_cosine"]),
                        .5 * (float(row["bge_previous_to_current"]) + float(row["bge_current_to_previous"])), (code, year, "BGE"))
            reviewed.add((code, year))
    assert reviewed == keys
    metadata = json.loads((args.results / "run_metadata.json").read_text())
    assert metadata["bge_encoded_windows"] == sum(int(r["bge_chunks_encoded"]) for r in manifest.values())
    published = metadata.get("published_snapshot", {})
    with args.database.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == published.get("input_db_sha256", metadata["input_db_sha256"])
    assert metadata.get("layout_db_sha256") == (file_hash(args.layout_database) if args.layout_database else None)
    assert metadata["correction_db_sha256"] == file_hash(CORRECTIONS)
    assert metadata["constituents_sha256"] == file_hash(COMPANIES)
    for name, expected in published.get("source_code_sha256", metadata["source_code_sha256"]).items():
        digest = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        assert digest == expected, name
    controls = csv_rows(args.results / "contrast_scores.csv")
    assert Counter(r["condition"] for r in controls) == dict.fromkeys(("identity", "paraphrase", "fact_change", "unrelated"), 16)
    assert all(float(r[m]) > .99999 for r in controls if r["condition"] == "identity" for m in METHODS)
    print(f"PASS {len(pairs)} annual pairs, {len(manifest)} source documents, {len(reviewed)} alignment records")
    print("PASS source database hash, source-code hashes, annual keys, four-year balance, score formulas and ranges")
    print("PASS all token spans contiguous; directional and symmetric BGE scores reconcile to stored alignments")
    print("PASS 64 controlled examples including 16 identity checks for all three methods")


if __name__ == "__main__":
    main()
