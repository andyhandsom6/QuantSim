"""Snapshot public annual consolidated revenue fields for the balanced CSI 2000 cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import json
from pathlib import Path
import csv
import time
from zoneinfo import ZoneInfo

import requests

YEARS = (2022, 2023, 2024, 2025)
SOURCES = {
    "f10": (
        "https://datacenter.eastmoney.com/securities/api/data/v1/get",
        "RPT_F10_FINANCE_MAINFINADATA",
        "SECUCODE,SECURITY_CODE,SECURITY_NAME_ABBR,ORG_TYPE,REPORT_DATE,REPORT_TYPE,"
        "NOTICE_DATE,UPDATE_DATE,CURRENCY,TOTALOPERATEREVE,TOTALOPERATEREVETZ",
    ),
    "income": (
        "https://datacenter-web.eastmoney.com/api/data/v1/get",
        "RPT_DMSK_FN_INCOME",
        "SECUCODE,SECURITY_CODE,REPORT_DATE,NOTICE_DATE,TOTAL_OPERATE_INCOME,"
        "INDUSTRY_CODE,INDUSTRY_NAME,REPORT_TYPE_CODE,DATA_STATE",
    ),
}


def basket(companies):
    exchanges = {"上海证券交易所": "SH", "深圳证券交易所": "SZ", "北京证券交易所": "BJ"}
    with companies.open(encoding="utf-8-sig", newline="") as stream:
        codes = [f"{row['stock_code']}.{exchanges[row['exchange']]}" for row in csv.DictReader(stream)]
    if len(codes) != len(set(codes)) or not codes:
        raise ValueError("The company manifest is empty or has duplicated security IDs")
    return codes


def request_batch(source, codes):
    endpoint, report, fields = SOURCES[source]
    dates = ",".join(f"'{year}-12-31'" for year in YEARS)
    securities = ",".join(f'"{code}"' for code in codes)
    params = {
        "reportName": report,
        "columns": fields,
        "filter": f"(SECUCODE in ({securities}))(REPORT_DATE in ({dates}))",
        "pageNumber": 1,
        "pageSize": 100,
        "sortColumns": "SECUCODE,REPORT_DATE",
        "sortTypes": "1,1",
    }
    for attempt in range(3):
        try:
            response = requests.get(endpoint, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
            result = payload["result"]
            rows = result["data"]
            if not payload["success"] or result["pages"] != 1 or result["count"] != len(rows):
                raise ValueError(f"Incomplete or unsuccessful batch for {source} {codes[0]}")
            return source, rows, response.url
        except (requests.RequestException, KeyError, TypeError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--companies", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    codes = basket(args.companies)
    batches = [codes[i:i + 24] for i in range(0, len(codes), 24)]
    snapshot = {
        "retrieved_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "sources": {source: {"requests": [], "rows": []} for source in SOURCES},
    }
    with ThreadPoolExecutor(max_workers=8) as executor:
        pending = [executor.submit(request_batch, source, batch) for source in SOURCES for batch in batches]
        for item in pending:
            source, rows, url = item.result()
            snapshot["sources"][source]["requests"].append(url)
            snapshot["sources"][source]["rows"].extend(rows)
    temporary = args.output.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as out:
        json.dump(snapshot, out, ensure_ascii=False)
    temporary.replace(args.output)
    for source, result in snapshot["sources"].items():
        print(f"{source}: {len(result['requests'])} requests, {len(result['rows'])} records", flush=True)


if __name__ == "__main__":
    main()
