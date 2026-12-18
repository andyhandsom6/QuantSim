"""Repeat the four-company float32 versus bfloat16 BGE check."""

import argparse
from pathlib import Path

from corpus import model_hashes
from sample import load_database
from run_experiment import CHECKPOINT, write_csv
from semantic import BGE, collect, compare, encoder_signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--layout-database", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if model_hashes(args.model_dir) != CHECKPOINT:
        raise ValueError("Model files differ from the original experiment checkpoint")

    corpus, _ = load_database(args.database, args.layout_database)
    by_length = sorted((doc for doc in corpus if doc.year == 2024), key=lambda doc: (len(doc.text), doc.code))
    codes = tuple(by_length[(2*i+1) * len(by_length) // 8].code for i in range(4))
    docs = [doc for doc in corpus if doc.code in codes and doc.year in (2023, 2024)]
    if len(docs) != 2 * len(codes):
        raise ValueError("Incomplete precision-check sample")

    scores = {}
    for dtype in ("float32", "bfloat16"):
        model = BGE(args.model_dir, dtype)
        embeddings = collect(model, docs, args.cache / dtype, encoder_signature(args.model_dir, dtype), 254, 0, 128)
        scores[dtype] = {code: compare(embeddings[code, 2023], embeddings[code, 2024])[0] for code in codes}
    rows = [
        {"stock_code": code, "fiscal_pair": "2023-2024", "float32_score": scores["float32"][code],
         "bfloat16_score": scores["bfloat16"][code],
         "absolute_difference": abs(scores["float32"][code] - scores["bfloat16"][code])}
        for code in codes
    ]
    write_csv(args.output, rows)
    print(f"Checked {len(rows)} pairs; maximum absolute difference {max(r['absolute_difference'] for r in rows):.8f}")


if __name__ == "__main__":
    main()
