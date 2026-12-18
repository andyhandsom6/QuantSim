"""Calculate and record all three year-over-year MD&A similarity measures."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import gzip
import importlib.metadata
from itertools import combinations
import json
import math
from pathlib import Path
import platform
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

from corpus import file_hash, model_hashes, normalize
from sample import COMPANIES, CORRECTIONS, load_database
from lexical import compute, score_texts
from semantic import BACKEND, BACKEND_PACKAGES, BGE, collect, compare, encode_short, encoder_signature

ROOT = Path(__file__).resolve().parent
METHODS = ("tfidf_cosine", "shingle5_jaccard", "bge_chunk_cosine")
MODEL = "BAAI/bge-small-zh-v1.5"
CHECKPOINT = {
    "config.json": "3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a",
    "model.safetensors": "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
}


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_lexical_cache(path, database_hash, layout_hash):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    signatures = (payload["database_sha256"], payload["corpus_py_sha256"], payload["lexical_py_sha256"])
    current = (database_hash, file_hash(ROOT / "corpus.py"), file_hash(ROOT / "lexical.py"))
    if (signatures != current or payload.get("layout_db_sha256") != layout_hash
            or payload.get("correction_db_sha256") != file_hash(CORRECTIONS)
            or payload.get("constituents_sha256") != file_hash(COMPANIES)
            or payload.get("sample_py_sha256") != file_hash(ROOT / "sample.py")):
        raise ValueError("Lexical cache was built from a different database or source version")
    scores = {(code, year): score for code, year, score in payload["scores"]}
    return scores, payload["idf_weights_squared"], payload["idf_default_squared"]


def add_stats(pairs, cohort, scope, summaries, agreement):
    for method in METHODS:
        a = np.array([pair[method] for pair in pairs])
        low, q1, md, q3, high = np.quantile(a, [0, .25, .5, .75, 1])
        summaries.append({
            "fiscal_pair": cohort, "sample": scope, "method": method, "n": len(a),
            "min": low, "p25": q1, "median": md, "p75": q3, "max": high,
            "mean": float(a.mean()), "sd": float(a.std(ddof=1)),
        })
    n_bottom = math.ceil(len(pairs) * .1)
    for lhs, rhs in combinations(METHODS, 2):
        x = ranks([pair[lhs] for pair in pairs])
        y = ranks([pair[rhs] for pair in pairs])
        low_l = {r["stock_code"] for r in sorted(pairs, key=lambda r: (r[lhs], r["stock_code"]))[:n_bottom]}
        low_r = {r["stock_code"] for r in sorted(pairs, key=lambda r: (r[rhs], r["stock_code"]))[:n_bottom]}
        shared = len(low_l & low_r)
        agreement.append({
            "fiscal_pair": cohort, "sample": scope, "method_a": lhs, "method_b": rhs, "n": len(pairs),
            "spearman_rho": float(np.corrcoef(x, y)[0, 1]), "bottom_per_method": n_bottom,
            "bottom_shared": shared, "bottom_overlap_fraction": shared / n_bottom,
        })


def ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    index = np.r_[0, np.flatnonzero(np.diff(sorted_values)) + 1, len(values)]
    output = np.empty(len(values), dtype=np.float64)
    for low, high in zip(index, index[1:]):
        output[order[low:high]] = (low + high + 1) / 2.0
    return output


def controls(model, weights, default, chunk_tokens):
    cases = json.loads((ROOT / "contrast_cases.json").read_text())
    results = []
    for idx, (name, raw, paraphrase, fact_change) in enumerate(cases):
        anchor = normalize(raw)
        first = encode_short(model, anchor, chunk_tokens)
        distractor = cases[(idx + 7) % len(cases)][1]
        for category, text in zip(("identity", "paraphrase", "fact_change", "unrelated"),
                                   (raw, paraphrase, fact_change, distractor)):
            variant = normalize(text)
            lexical = score_texts(anchor, variant, weights, default)
            embed = compare(first, encode_short(model, variant, chunk_tokens))[0]
            scores = {method: lexical[method] for method in METHODS[:-1]}
            scores[METHODS[-1]] = embed
            if category == "identity" and not all(.99999 <= v <= 1 for v in scores.values()):
                raise ValueError(f"Identity check failed: {name}")
            results.append({"case": name, "condition": category, "reference_text": raw, "comparison_text": text, **scores})
    summary = []
    for method in METHODS:
        by_category = {}
        for name in ("identity", "paraphrase", "fact_change", "unrelated"):
            by_category[name] = [r[method] for r in results if r["condition"] == name]
        a = np.array(by_category["paraphrase"])
        b = np.array(by_category["fact_change"])
        u = np.array(by_category["unrelated"])
        summary.append({
            "method": method, "n": len(cases), **{f"{k}_median": float(np.median(v)) for k, v in by_category.items()},
            "paraphrase_beats_fact_change": int((a > b + 1e-6).sum()),
            "paraphrase_ties_fact_change": int((np.abs(a - b) <= 1e-6).sum()),
            "paraphrase_beats_unrelated": int((a > u + 1e-6).sum()),
        })
    return results, summary


def describe_doc(doc, encoded):
    vectors, spans, tokens, all_chunks = encoded
    represented = int((spans[:, 1] - spans[:, 0]).sum())
    return {
        "stock_code": doc.code, "initial_name": doc.name, "fiscal_year": doc.year, "disclosure_date": doc.date,
        "source_pdf_url": doc.url, "mda_heading": doc.heading, "pdf_start_page": doc.first_page,
        "pdf_end_page": doc.last_page, "extraction_method": doc.extraction, "ocr_pages": doc.ocr_pages,
        "mda_text_sha256": doc.text_sha256, "normalized_text_sha256": doc.clean_sha256,
        "original_cjk_chars": doc.cjk_count, "normalized_chars": len(doc.text),
        "bge_input_tokens": tokens, "bge_encoded_tokens": represented,
        "bge_token_coverage": represented / tokens, "bge_chunks_possible": all_chunks, "bge_chunks_encoded": len(vectors),
    }


def emit_pairs(output, scores, docs, embedded):
    lookup = {(d.code, d.year): d for d in docs}
    reports = [describe_doc(d, embedded[(d.code, d.year)]) for d in docs]
    clean_reports = {(r["stock_code"], r["fiscal_year"]): r for r in reports}
    stable = {code for code, n in Counter(d.code for d in docs).items() if n == 4}
    if len(stable) * 4 != len(docs):
        raise ValueError("Expected a balanced four-year corpus")
    write_csv(output / "document_manifest.csv", reports)
    groups = {year: [] for year in (2023, 2024, 2025)}
    with gzip.open(output / "semantic_alignment.jsonl.gz", "wt", encoding="utf-8") as f:
        for (code, year), lexical in sorted(scores.items()):
            prior, current = lookup[(code, year - 1)], lookup[(code, year)]
            p_report, c_report = clean_reports[(code, year - 1)], clean_reports[(code, year)]
            semantic, backward, forward, farthest, before, after = compare(
                embedded[(code, year - 1)], embedded[(code, year)], detail=True
            )
            row = {
                "stock_code": code, "initial_name": current.name, "previous_fiscal_year": year - 1,
                "current_fiscal_year": year, "previous_disclosure_date": prior.date,
                "current_disclosure_date": current.date, "common_four_year_sample": int(code in stable),
                "previous_pdf_url": prior.url, "current_pdf_url": current.url,
                "previous_ocr_pages": prior.ocr_pages, "current_ocr_pages": current.ocr_pages,
                "previous_char_count": len(prior.text), "current_char_count": len(current.text),
                **lexical, "bge_chunk_cosine": semantic,
                "bge_previous_to_current": backward, "bge_current_to_previous": forward,
                "bge_previous_windows": len(before), "bge_current_windows": len(after),
                "bge_previous_coverage": p_report["bge_token_coverage"], "bge_current_coverage": c_report["bge_token_coverage"],
                "bge_current_least_matched_start_token": after[farthest][0],
                "bge_current_least_matched_end_token": after[farthest][1],
                "bge_current_least_matched_similarity": after[farthest][3],
            }
            for method in METHODS:
                if not math.isfinite(row[method]) or not 0 <= row[method] <= 1:
                    raise ValueError(f"Out-of-bounds score for {code} {year} {method}")
                row[f"change_{method}"] = 1 - row[method]
            groups[year].append(row)
            f.write(json.dumps({
                "stock_code": code, "previous_fiscal_year": year - 1, "current_fiscal_year": year,
                "previous_windows": before, "current_windows": after,
            }, ensure_ascii=False) + "\n")
    summaries, agreement, divergences = [], [], []
    for year, group in groups.items():
        if {row["stock_code"] for row in group} != stable or len(group) != len(stable):
            raise ValueError(f"Year {year} expected one pair per cohort company")
        cohort = f"{year-1}-{year}"
        add_stats(group, cohort, "balanced_four_year", summaries, agreement)
        for method in METHODS:
            values = (ranks([pair[method] for pair in group]) - .5) / len(group)
            for row, rank in zip(group, values):
                row[f"pct_{method}"] = rank
        write_csv(output / f"similarity_{cohort}.csv", group)
        for row in group:
            row["bge_minus_mean_lexical_pct"] = row["pct_bge_chunk_cosine"] - .5 * (
                row["pct_tfidf_cosine"] + row["pct_shingle5_jaccard"]
            )
        ordered = sorted(group, key=lambda row: (row["bge_minus_mean_lexical_pct"], row["stock_code"]))
        divergences.extend(ordered[:5] + list(reversed(ordered[-5:])))
    write_csv(output / "method_summary.csv", summaries)
    write_csv(output / "rank_agreement.csv", agreement)
    write_csv(output / "largest_rank_divergences.csv", divergences)
    return reports, groups, summaries, agreement


def main():
    setup = argparse.ArgumentParser(description=__doc__)
    setup.add_argument("--database", type=Path, required=True)
    setup.add_argument("--layout-database", type=Path)
    setup.add_argument("--model-dir", type=Path, required=True)
    setup.add_argument("--output", type=Path, required=True)
    setup.add_argument("--cache", type=Path, required=True)
    setup.add_argument("--lexical-cache", type=Path)
    setup.add_argument("--workers", type=int, default=5)
    setup.add_argument("--chunk-tokens", type=int, default=254)
    setup.add_argument("--max-windows", type=int, default=0)
    setup.add_argument("--batch-size", type=int, default=128)
    setup.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    config = setup.parse_args()
    if config.workers < 1 or not 1 <= config.chunk_tokens <= 510 or config.max_windows < 0 or config.batch_size < 1:
        setup.error("Invalid worker, chunk or batch settings")
    if config.output.exists():
        setup.error(f"Output directory already exists: {config.output}")
    start = time.monotonic()
    started_at = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    source_hash = file_hash(config.database)
    layout_hash = file_hash(config.layout_database) if config.layout_database else None
    model_files = model_hashes(config.model_dir)
    if model_files != CHECKPOINT:
        raise ValueError(f"The source model files do not match the verified checkpoint: {model_files}")
    docs, absent = load_database(config.database, config.layout_database)
    if config.lexical_cache:
        lexical, weights, default = read_lexical_cache(config.lexical_cache, source_hash, layout_hash)
    else:
        lexical, weights, default = compute(docs, config.workers)
    model = BGE(config.model_dir, config.dtype)
    embedded = collect(model, docs, config.cache, encoder_signature(config.model_dir, config.dtype),
                       config.chunk_tokens, config.max_windows, config.batch_size)
    config.output.mkdir(parents=True)
    reports, groups, _, _ = emit_pairs(config.output, lexical, docs, embedded)
    with gzip.open(config.output / "idf_2022.json.gz", "wt", encoding="utf-8") as file:
        json.dump({"reference_year": 2022, "n_documents": sum(d.year == 2022 for d in docs), "unseen_term_idf": math.sqrt(default),
                   "idf": {term: math.sqrt(value) for term, value in sorted(weights.items())}},
                  file, ensure_ascii=False)
    control_rows, control_summary = controls(model, weights, default, config.chunk_tokens)
    write_csv(config.output / "contrast_scores.csv", control_rows)
    write_csv(config.output / "contrast_summary.csv", control_summary)
    write_csv(config.output / "missing_reports.csv", [
        {"stock_code": code, "fiscal_year": y, "reason": reason, "source_url": url}
        for code, y, reason, url in absent
    ])
    metadata = {
        "start_at": started_at, "end_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "runtime_seconds": round(time.monotonic() - start, 3), "python_version": platform.python_version(),
        "platform": platform.platform(), "packages": {p: importlib.metadata.version(p)
            for p in ("jieba", "numpy", "tokenizers", *BACKEND_PACKAGES)},
        "input_db_filename": config.database.name, "input_db_sha256": source_hash,
        "correction_db_sha256": file_hash(CORRECTIONS), "constituents_sha256": file_hash(COMPANIES),
        "layout_db_filename": config.layout_database.name if config.layout_database else None,
        "layout_db_sha256": layout_hash,
        "source_code_sha256": {name: file_hash(ROOT / name) for name in (
            "corpus.py", "sample.py", "lexical.py", "semantic.py", f"semantic_{BACKEND}.py", "run_experiment.py", "contrast_cases.json")},
        "documents": len(docs), "idf_reference_fiscal_year": 2022, "idf_reference_documents": sum(d.year == 2022 for d in docs),
        "idf_reference_vocabulary": len(weights), "idf_unseen_term_weight": math.sqrt(default),
        "pairs_by_current_fiscal_year": {year: len(rows) for year, rows in groups.items()},
        "model": MODEL, "model_files_sha256": model_files, "weights_source": "https://www.modelscope.cn/models/BAAI/bge-small-zh-v1.5",
        "bge_backend": BACKEND, "bge_dtype": config.dtype,
        "bge_content_tokens_per_chunk_limit": config.chunk_tokens, "bge_max_windows_per_doc": config.max_windows,
        "bge_batch_size": config.batch_size, "bge_dimension": model.args.hidden_size,
        "bge_kernel_max_abs_difference": model.max_kernel_difference,
        "bge_precision_probe_max_cosine_difference": model.max_pooling_cosine_difference,
        "bge_encoded_windows": sum(r["bge_chunks_encoded"] for r in reports),
        "bge_token_coverage_totals": {
            "full": sum(r["bge_input_tokens"] for r in reports), "encoded": sum(r["bge_encoded_tokens"] for r in reports),
        },
        "notes": "Fiscal years. Chunk offsets and indices are 0-based. No external API used for scoring.",
    }
    (config.output / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: metadata[k] for k in ("pairs_by_current_fiscal_year", "bge_encoded_windows", "bge_token_coverage_totals", "runtime_seconds")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
