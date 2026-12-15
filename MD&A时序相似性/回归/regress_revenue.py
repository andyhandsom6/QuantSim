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


def load_revenue(snapshot):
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
            or not revenue["revenue_cny"].gt(0).all() or revenue.duplicated(keys).any()):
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
    if not np.allclose(revenue.loc[matched, "revenue_cny"], revenue.loc[matched, "statement_revenue_cny"],
                       rtol=0, atol=.01):
        raise ValueError("Revenue differs between F10 and the consolidated income table")

    past = revenue[keys + ["revenue_cny"]].rename(columns={"revenue_cny": "prior_revenue_cny"})
    past["fiscal_year"] += 1
    revenue = revenue.merge(past, on=keys, how="left", validate="1:1")
    revenue["growth_pct"] = 100 * (revenue["revenue_cny"] / revenue["prior_revenue_cny"] - 1)
    verified = revenue["growth_pct"].notna() & revenue["vendor_growth_pct"].notna()
    if not np.allclose(revenue.loc[verified, "growth_pct"], revenue.loc[verified, "vendor_growth_pct"],
                       rtol=0, atol=1e-8):
        raise ValueError("Computed growth differs from the vendor YoY field")
    return revenue.sort_values(keys)


def join_panel(score_dir, revenue):
    score_rows = []
    fields = ["stock_code", "initial_name", "current_fiscal_year", "current_disclosure_date",
              "current_pdf_url", "common_four_year_sample", *METHODS]
    for year in SIGNAL_YEARS:
        score_rows.append(pd.read_csv(score_dir / f"similarity_{year-1}-{year}.csv",
                                      dtype={"stock_code": str}, usecols=fields))
    scores = pd.concat(score_rows, ignore_index=True).rename(columns={"current_fiscal_year": "fiscal_year"})
    scores["current_disclosure_date"] = dates(scores["current_disclosure_date"])
    keys = ["stock_code", "fiscal_year"]
    fields = keys + ["revenue_cny", "growth_pct", "revenue_disclosed_at"]
    future = revenue[fields].rename(columns={
        "revenue_cny": "next_revenue_cny", "growth_pct": "next_growth_pct",
        "revenue_disclosed_at": "next_revenue_disclosed_at",
    }).copy()
    future["fiscal_year"] -= 1
    panel = scores.merge(revenue[fields + ["org_type", "industry_name", "revenue_updated_at"]],
                         on=keys, how="left", validate="1:1").merge(future, on=keys, how="left", validate="1:1")
    eligible = panel["next_growth_pct"].notna()
    if not panel["revenue_cny"].notna().all() or not panel["fiscal_year"].gt(2022).all():
        raise ValueError("Missing signal-year revenues or invalid fiscal years")
    if not panel.loc[eligible, "next_revenue_disclosed_at"].gt(panel.loc[eligible, "current_disclosure_date"]).all():
        raise ValueError("A next-year revenue date was not strictly after the signal date")
    panel["outcome_fiscal_year"] = panel["fiscal_year"] + 1
    panel["status"] = "included"
    panel.loc[panel["fiscal_year"].eq(2025), "status"] = "FY2026 outcome pending"
    panel.loc[panel["fiscal_year"].lt(2025) & ~eligible, "status"] = "future annual revenue missing"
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
    cutoff = max(train["next_revenue_disclosed_at"].max(), test["current_disclosure_date"].max())
    if not test["next_revenue_disclosed_at"].gt(cutoff).all():
        raise ValueError("Holdout outcomes overlap the retrospective forecast cutoff")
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
                "retrospective_cutoff": cutoff.date().isoformat(), "rmse_pp": np.sqrt(scores[name]),
                "mae_pp": np.mean(np.abs(err)), "oos_r_squared_vs_matched_baseline": 1 - scores[name] / scores["no_text"],
            })
            predictions[f"{spec}_{name}_prediction_pct"] = prediction
    return pd.DataFrame(rows), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    revenue = load_revenue(args.snapshot)
    panel = join_panel(args.scores, revenue)
    sample = panel[panel["status"].eq("included")].copy()
    if sample.groupby("fiscal_year").size().to_dict() != {2023: 499, 2024: 499}:
        raise ValueError("The expected regression sample has changed")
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
    metadata = {
        "date": date.today().isoformat(), "sample_observations": len(sample),
        "companies": sample["stock_code"].nunique(),
        "n_revenue_rows": len(revenue), "n_income_cross_checks": int(revenue["statement_revenue_cny"].notna().sum()),
        "n_yoy_cross_checks": int(revenue["growth_pct"].notna().sum()),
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
