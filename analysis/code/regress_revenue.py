"""Link each fiscal-year MD&A change to subsequent annual revenue growth and fit OLS."""

import argparse
from datetime import date
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

METHODS = ("tfidf_cosine", "shingle5_jaccard", "bge_chunk_cosine")
SIGNAL_YEARS = (2023, 2024, 2025)


def dates(series):
    return pd.to_datetime(series.str[:10], format="%Y-%m-%d")


def load_revenue(snapshot, confirmations=None):
    with gzip.open(snapshot, "rt", encoding="utf-8") as f:
        sources = json.load(f)["sources"]
    keys = ["stock_code", "fiscal_year"]
    revenue = pd.DataFrame(sources["f10"]["rows"]).rename(columns={
        "SECURITY_CODE": "stock_code", "TOTALOPERATEREVE": "revenue_cny",
        "TOTALOPERATEREVETZ": "vendor_growth_pct", "ORG_TYPE": "org_type",
        "NOTICE_DATE": "revenue_disclosed_at", "UPDATE_DATE": "revenue_updated_at",
    })
    revenue["fiscal_year"] = dates(revenue["REPORT_DATE"]).dt.year
    for key in ("revenue_disclosed_at", "revenue_updated_at"):
        revenue[key] = dates(revenue[key])
    if (not revenue["CURRENCY"].eq("CNY").all() or not revenue["REPORT_TYPE"].eq("年报").all()
            or not np.isfinite(revenue["revenue_cny"].dropna()).all() or revenue.duplicated(keys).any()):
        raise ValueError("Invalid annual CNY revenue snapshot")

    statement = pd.DataFrame(sources["income"]["rows"]).rename(columns={
        "SECURITY_CODE": "stock_code", "TOTAL_OPERATE_INCOME": "statement_revenue_cny",
        "INDUSTRY_NAME": "industry_name",
    })
    statement["fiscal_year"] = dates(statement["REPORT_DATE"]).dt.year
    statement = statement[keys + ["statement_revenue_cny", "industry_name"]]
    revenue = revenue[keys + ["revenue_cny", "vendor_growth_pct", "org_type", "revenue_disclosed_at",
                              "revenue_updated_at"]].merge(statement, on=keys, how="left", validate="1:1")
    matched = revenue["statement_revenue_cny"].notna()
    revenue["income_check"] = "statement missing"
    revenue.loc[matched, "income_check"] = np.where(
        np.isclose(revenue.loc[matched, "revenue_cny"], revenue.loc[matched, "statement_revenue_cny"],
                   rtol=0, atol=.01), "matched", "different")

    revenue["revenue_source_url"] = pd.Series(index=revenue.index, dtype="string")
    revenue["revenue_source"] = "Eastmoney F10"
    revenue.loc[revenue["revenue_cny"].isna(), "revenue_source"] = "missing"
    if confirmations is not None:
        confirmed = pd.read_csv(confirmations, dtype={"stock_code": str}).set_index(keys)
        for key, row in confirmed.iterrows():
            missing = revenue["stock_code"].eq(key[0]) & revenue["fiscal_year"].eq(key[1])
            if missing.sum() != 1 or not revenue.loc[missing, ["revenue_cny", "statement_revenue_cny"]].isna().all().all():
                raise ValueError(f"Annual report confirmation would overwrite vendor data: {key}")
            revenue.loc[missing, "revenue_cny"] = row["revenue_cny"]
            revenue.loc[missing, "revenue_source"] = "annual report PDF"
            revenue.loc[missing, "revenue_source_url"] = row["source_url"]

    past = revenue[keys + ["revenue_cny"]].rename(columns={"revenue_cny": "prior_revenue_cny"})
    past["fiscal_year"] += 1
    revenue = revenue.merge(past, on=keys, how="left", validate="1:1")
    positive_prior = revenue["prior_revenue_cny"].where(revenue["prior_revenue_cny"].gt(0))
    revenue["growth_pct"] = 100 * (revenue["revenue_cny"] / positive_prior - 1)
    verified = revenue["growth_pct"].notna() & revenue["vendor_growth_pct"].notna()
    revenue["yoy_check"] = "no comparison"
    revenue.loc[verified, "yoy_check"] = np.where(
        np.isclose(revenue.loc[verified, "growth_pct"], revenue.loc[verified, "vendor_growth_pct"],
                   rtol=0, atol=1e-8), "matched", "different")
    return revenue.sort_values(keys)


def join_panel(score_dir, revenue):
    score_rows = []
    fields = ["stock_code", "initial_name", "current_fiscal_year", "current_disclosure_date",
              "previous_disclosure_date", "current_pdf_url", "common_four_year_sample", *METHODS]
    for year in SIGNAL_YEARS:
        score_rows.append(pd.read_csv(score_dir / f"similarity_{year-1}-{year}.csv",
                                      dtype={"stock_code": str}, usecols=fields))
    scores = pd.concat(score_rows, ignore_index=True).rename(columns={"current_fiscal_year": "fiscal_year"})
    for field in ("previous_disclosure_date", "current_disclosure_date"):
        scores[field] = dates(scores[field])
    keys = ["stock_code", "fiscal_year"]
    fields = keys + ["revenue_cny", "growth_pct", "revenue_disclosed_at"]
    future = revenue[fields].rename(columns={
        "revenue_cny": "next_revenue_cny", "growth_pct": "next_growth_pct",
        "revenue_disclosed_at": "next_revenue_disclosed_at",
    }).copy()
    future["fiscal_year"] -= 1
    panel = scores.merge(revenue[fields + ["org_type", "industry_name", "revenue_updated_at"]],
                         on=keys, how="left", validate="1:1").merge(future, on=keys, how="left", validate="1:1")
    if not panel["fiscal_year"].isin(SIGNAL_YEARS).all() or not panel["common_four_year_sample"].eq(1).all():
        raise ValueError("Scores do not constitute a balanced four-year cohort")
    panel["signal_ready_at"] = panel[["previous_disclosure_date", "current_disclosure_date",
                                      "revenue_disclosed_at"]].max(axis=1)
    panel["outcome_fiscal_year"] = panel["fiscal_year"] + 1
    panel["status"] = "included"
    panel.loc[~panel["next_revenue_disclosed_at"].gt(panel["signal_ready_at"]), "status"] = (
        "future revenue disclosure not after signal"
    )
    panel.loc[panel["next_growth_pct"].isna(), "status"] = "future annual growth unavailable"
    panel.loc[panel["growth_pct"].isna() | ~panel["revenue_cny"].gt(0), "status"] = (
        "missing current growth or nonpositive current revenue"
    )
    panel.loc[panel["fiscal_year"].eq(2025), "status"] = "FY2026 outcome pending"
    return panel


def fit(frame, formula, pooled):
    linear = smf.ols(formula, frame, missing="raise")
    if pooled:
        return linear.fit(cov_type="cluster", cov_kwds={"groups": frame["stock_code"]}, use_t=True)
    return linear.fit(cov_type="HC3", use_t=True)


def add_predictors(data, means, stds):
    for name in METHODS:
        data[f"z_change_{name}"] = (1 - data[name] - means[name]) / stds[name]
    return data


def run_models(sample):
    rows = []
    subsets = {"pooled": sample, "2023_to_2024": sample[sample["fiscal_year"].eq(2023)],
               "2024_to_2025": sample[sample["fiscal_year"].eq(2024)]}
    for label, frame in subsets.items():
        pooled = label == "pooled"
        year = " + C(fiscal_year)" if pooled else ""
        specs = {
            "baseline": ("next_growth_pct", "1" + year),
            "controls": ("next_growth_pct", "1" + year + " + log_revenue + growth_pct"),
            "winsorized_controls": ("next_growth_winsor_pct", "1" + year + " + log_revenue + growth_winsor_pct"),
        } if pooled else {"baseline": ("next_growth_pct", "1")}
        for spec, (y, base_terms) in specs.items():
            base = fit(frame, f"{y} ~ {base_terms}", pooled)
            results = []
            for name in METHODS:
                x = f"z_change_{name}"
                result = fit(frame, f"{y} ~ {base_terms} + {x}", pooled)
                lower, upper = result.conf_int().loc[x]
                results.append({
                    "sample": label, "specification": spec, "method": name,
                    "n": int(result.nobs), "companies": frame["stock_code"].nunique(),
                    "se_type": "company_cluster" if pooled else "HC3", "coef_pp_per_sd": result.params[x],
                    "robust_se": result.bse[x], "t": result.tvalues[x], "p_value": result.pvalues[x],
                    "ci95_low": lower, "ci95_high": upper, "r_squared": result.rsquared,
                    "adjusted_r_squared": result.rsquared_adj, "baseline_r_squared": base.rsquared,
                    "incremental_r_squared": result.rsquared - base.rsquared,
                })
            corrected = multipletests([r["p_value"] for r in results], method="holm")[1]
            for row, p in zip(results, corrected):
                row["p_holm_three_methods"] = p
            rows.extend(results)
    return pd.DataFrame(rows)


def temporal_holdout(sample):
    train = sample[sample["fiscal_year"].eq(2023)].copy()
    test = sample[sample["fiscal_year"].eq(2024)].copy()
    changes = 1 - train[list(METHODS)]
    add_predictors(train, changes.mean(), changes.std(ddof=0))
    add_predictors(test, changes.mean(), changes.std(ddof=0))
    cutoff = train["next_revenue_disclosed_at"].max()
    test_count = len(test)
    ready = test["signal_ready_at"].clip(lower=cutoff)
    test = test[test["next_revenue_disclosed_at"].gt(ready)].copy()
    if test.empty:
        raise ValueError("No test outcome occurs after both training labels and the test company signal")
    rows = []
    predictions = test[["stock_code", "initial_name", "next_growth_pct"]].copy()
    for spec, base in (("baseline", "1"), ("controls", "1 + log_revenue + growth_pct")):
        scores = {}
        for name in ("no_text", *METHODS):
            terms = base if name == "no_text" else base + f" + z_change_{name}"
            prediction = smf.ols(f"next_growth_pct ~ {terms}", train, missing="raise").fit().predict(test)
            err = test["next_growth_pct"] - prediction
            scores[name] = float(np.mean(err ** 2))
            rows.append({
                "specification": spec, "method": name, "train_n": len(train), "test_n": len(test),
                "retrospective_cutoff": cutoff.date().isoformat(),
                "test_excluded_by_time": test_count - len(test), "rmse_pp": np.sqrt(scores[name]),
                "mae_pp": np.mean(np.abs(err)), "oos_r_squared_vs_matched_baseline": 1 - scores[name] / scores["no_text"],
            })
            predictions[f"{spec}_{name}_prediction_pct"] = prediction
    return pd.DataFrame(rows), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--confirmations", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    revenue = load_revenue(args.snapshot, args.confirmations)
    panel = join_panel(args.scores, revenue)
    sample = panel[panel["status"].eq("included")].copy()
    if set(sample["fiscal_year"]) != {2023, 2024}:
        raise ValueError("Expected eligible observations in both outcome vintages")
    sample["log_revenue"] = np.log(sample["revenue_cny"])
    bounds = {}
    for src, dest in (("next_growth_pct", "next_growth_winsor_pct"), ("growth_pct", "growth_winsor_pct")):
        group = sample.groupby("fiscal_year")[src]
        low, high = group.transform("quantile", q=.01), group.transform("quantile", q=.99)
        sample[dest] = sample[src].clip(low, high)
        bounds[src] = {str(year): group.quantile([.01, .99]).loc[year].tolist() for year in (2023, 2024)}
    changes = 1 - sample[list(METHODS)]
    means, stds = changes.mean(), changes.std(ddof=0)
    add_predictors(sample, means, stds)
    regressions = run_models(sample)
    oos, predictions = temporal_holdout(sample)
    args.output.mkdir(parents=True)
    for name, table in {
        "annual_revenue": revenue, "all_signal_pairs": panel, "regression_sample": sample,
        "ols_results": regressions, "temporal_holdout": oos, "holdout_predictions": predictions,
    }.items():
        table.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    inputs = [args.snapshot, *[args.scores / f"similarity_{year-1}-{year}.csv" for year in SIGNAL_YEARS]]
    if args.confirmations:
        inputs.append(args.confirmations)
    metadata = {
        "date": date.today().isoformat(), "sample_observations": len(sample),
        "companies": sample["stock_code"].nunique(),
        "n_revenue_rows": len(revenue),
        "revenue_sources": revenue["revenue_source"].value_counts().to_dict(),
        "income_checks": revenue["income_check"].value_counts().to_dict(),
        "yoy_checks": revenue["yoy_check"].value_counts().to_dict(),
        "sample_by_signal_year": sample.groupby("fiscal_year").size().to_dict(),
        "signal_status_counts": panel.groupby("status").size().to_dict(),
        "standardization": {"change_mean": means.to_dict(), "change_sd": stds.to_dict()}, "winsor_limits": bounds,
        "package_versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "statsmodels")},
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(regressions[["sample", "specification", "method", "coef_pp_per_sd", "p_value", "r_squared",
                       "incremental_r_squared"]].to_string(index=False), flush=True)
    print(oos.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
