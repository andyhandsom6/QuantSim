"""Reconcile fixed samples and compare the original and layout-based experiments."""

import argparse
import math
from pathlib import Path

import pandas as pd


METHODS = ("tfidf_cosine", "shingle5_jaccard", "bge_chunk_cosine")
PERIODS = ("2022-2023", "2023-2024", "2024-2025")


def read_scores(folder, filename):
    return pd.read_csv(folder / filename, dtype={"stock_code": str})


def verify_fixed_sample(original, layout, filename, keys, columns):
    before = read_scores(original, filename).set_index(keys).sort_index()
    after = read_scores(layout, filename).set_index(keys).sort_index()
    pd.testing.assert_index_equal(before.index, after.index)
    pd.testing.assert_frame_equal(before[columns], after[columns], check_exact=True)


def compare_similarities(original, layout):
    rows = []
    filename_fields = ["initial_name", "previous_disclosure_date", "current_disclosure_date", "common_four_year_sample"]
    for period in PERIODS:
        filename = f"similarity_{period}.csv"
        verify_fixed_sample(original, layout, filename, ["stock_code", "current_fiscal_year"], filename_fields)
        before = read_scores(original, filename).set_index("stock_code").sort_index()
        after = read_scores(layout, filename).set_index("stock_code").sort_index()
        for method in METHODS:
            old, new = before[method], after[method]
            bottom_n = math.ceil(len(old) / 10)
            shared = len(set(old.nsmallest(bottom_n).index) & set(new.nsmallest(bottom_n).index))
            rows.append({"fiscal_pair": period, "method": method, "n": len(old),
                         "original_median": old.median(), "layout_median": new.median(),
                         "median_delta": new.median() - old.median(),
                         "pairwise_absolute_delta_p90": (new - old).abs().quantile(.9),
                         "spearman_original_layout": old.rank().corr(new.rank()),
                         "bottom_n": bottom_n, "bottom_shared": shared})
    return pd.DataFrame(rows)


def joined_comparison(original, layout, filename, keys, fixed, metrics):
    verify_fixed_sample(original, layout, filename, keys, fixed)
    old, new = (read_scores(folder, filename)[keys + metrics] for folder in (original, layout))
    merged = old.merge(new, on=keys, suffixes=("_original", "_layout"), validate="one_to_one")
    for metric in metrics:
        merged[f"{metric}_delta"] = merged[f"{metric}_layout"] - merged[f"{metric}_original"]
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-scores", type=Path, required=True)
    parser.add_argument("--layout-scores", type=Path, required=True)
    parser.add_argument("--original-regression", type=Path, required=True)
    parser.add_argument("--layout-regression", type=Path, required=True)
    args = parser.parse_args()
    before, after = args.original_regression, args.layout_regression
    verify_fixed_sample(before, after, "all_signal_pairs.csv", ["stock_code", "fiscal_year"],
                        ["initial_name", "current_disclosure_date", "next_revenue_disclosed_at", "status",
                         "revenue_cny", "growth_pct", "next_revenue_cny", "next_growth_pct"])
    sim = compare_similarities(args.original_scores, args.layout_scores)
    ols = joined_comparison(before, after, "ols_results.csv", ["sample", "specification", "method"],
                            ["n", "companies", "se_type"],
                            ["coef_pp_per_sd", "p_value", "p_holm_three_methods", "incremental_r_squared",
                             "baseline_r_squared"])
    if not ols["baseline_r_squared_delta"].abs().le(1e-12).all():
        raise ValueError("The no-text OLS baseline differs beyond floating-point tolerance")
    holdout = joined_comparison(before, after, "temporal_holdout.csv", ["specification", "method"],
                                ["train_n", "test_n", "retrospective_cutoff"],
                                ["rmse_pp", "mae_pp", "oos_r_squared_vs_matched_baseline"])
    sim.to_csv(args.layout_scores / "original_vs_layout.csv", index=False, encoding="utf-8-sig")
    ols.to_csv(after / "ols_original_vs_layout.csv", index=False, encoding="utf-8-sig")
    holdout.to_csv(after / "holdout_original_vs_layout.csv", index=False, encoding="utf-8-sig")
    print(f"PASS fixed fiscal pairs, regression outcomes and eligibility; compared {len(sim)} similarity summaries, "
          f"{len(ols)} OLS rows, {len(holdout)} holdout rows")


if __name__ == "__main__":
    main()
