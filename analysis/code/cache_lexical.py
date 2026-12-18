"""Optional precompute command for the two full-report lexical methods."""

import argparse
import gzip
import json
from pathlib import Path

from corpus import file_hash
from sample import COMPANIES, CORRECTIONS, load_database
from lexical import compute


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--database", type=Path, required=True)
    cli.add_argument("--layout-database", type=Path)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    docs, _ = load_database(args.database, args.layout_database)
    scores, weights, default = compute(docs, args.workers)
    payload = {
        "database_sha256": file_hash(args.database),
        "correction_db_sha256": file_hash(CORRECTIONS), "constituents_sha256": file_hash(COMPANIES),
        "layout_db_sha256": file_hash(args.layout_database) if args.layout_database else None,
        "corpus_py_sha256": file_hash(Path(__file__).with_name("corpus.py")),
        "sample_py_sha256": file_hash(Path(__file__).with_name("sample.py")),
        "lexical_py_sha256": file_hash(Path(__file__).with_name("lexical.py")),
        "scores": [[code, year, row] for (code, year), row in sorted(scores.items())],
        "idf_weights_squared": weights,
        "idf_default_squared": default,
    }
    args.cache.parent.mkdir(exist_ok=True, parents=True)
    stage = args.cache.with_suffix(".tmp")
    with gzip.open(stage, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    stage.replace(args.cache)
    print(f"Saved {len(scores)} scored pairs to {args.cache}", flush=True)


if __name__ == "__main__":
    main()
