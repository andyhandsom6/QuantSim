"""Recover alternative annual-report titles and investigate unresolved company-years."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date
import json
from pathlib import Path
import time

from harvest import CNINFO, atomic_json, cn_candidate, em_candidates, get_pdf, request_json, write_csv


MARKET_DATA = 'https://datacenter-web.eastmoney.com/api/data/v1/get'


def listing_dates(codes):
    quoted = ','.join(f'"{code}"' for code in codes)
    result = request_json('GET', MARKET_DATA, params={
        'reportName': 'RPT_F10_BASIC_ORGINFO', 'columns': 'SECURITY_CODE,LISTING_DATE',
        'filter': f'(SECURITY_CODE in ({quoted}))', 'pageSize': len(codes), 'pageNumber': 1,
        'source': 'WEB', 'client': 'WEB',
    })
    rows = (result.get('result') or {}).get('data') or []
    return {r['SECURITY_CODE']: r['LISTING_DATE'][:10] for r in rows if r.get('LISTING_DATE')}


def search_company(job):
    code, org, last = job
    parameters = {'pageNum': 1, 'pageSize': 30, 'tabName': 'fulltext', 'column': 'szse', 'stock': f'{code},{org}',
                  'category': 'category_ndbg_szsh;', 'seDate': f'2023-01-01~{last}', 'searchkey': ''}
    reply = request_json('POST', CNINFO, headers={'Referer': 'https://www.cninfo.com.cn/'}, data=parameters)
    return [cn_candidate(row) for row in reply.get('announcements') or [] if row.get('secCode') == code]


def main():
    root = Path.cwd()
    data = root / 'data'
    pending = data / 'supplement_pending'
    pending.touch()
    base_catalog = json.loads((data / 'catalog.json').read_text(encoding='utf-8'))
    missing = {(r['stock_code'], r['fiscal_year']) for r in base_catalog if not r['candidates']}
    all_codes = sorted({code for code, _ in missing})
    recovered = defaultdict(dict)
    orgs = {}
    for cached in sorted((data / 'metadata_cache').glob('*.json')):
        for row in json.loads(cached.read_text(encoding='utf-8')):
            if 'secCode' in row:
                if row['secCode'] not in all_codes:
                    continue
                if row.get('orgId'):
                    orgs[row['secCode']] = row['orgId']
                pairs = [cn_candidate(row)]
            else:
                pairs = em_candidates(row)
            for key, result in pairs:
                if key in missing:
                    recovered[key][result['url']] = result
    print('Recovered title variants', len(recovered), flush=True)
    unapplied = sorted({code for code, year in missing - recovered.keys()})
    dates = {}
    with ThreadPoolExecutor(8) as pool:
        for result in pool.map(listing_dates, [unapplied[i:i + 35] for i in range(0, len(unapplied), 35)]):
            dates.update(result)
        need_search = sorted({code for code, year in missing - recovered.keys()
                              if code in orgs and dates.get(code, '1900-01-01') <= f'{year}-12-31'})
        print('Listing dates found', len(dates), 'targeted CNINFO searches', len(need_search), flush=True)
        for batch in pool.map(search_company, [(c, orgs[c], date(2026, 12, 17)) for c in need_search]):
            for key, result in batch:
                if key in missing:
                    recovered[key][result['url']] = result
        manual = data / 'verified_source_overrides.json'
        if manual.is_file():
            for record in json.loads(manual.read_text(encoding='utf-8')):
                key = record['stock_code'], record['fiscal_year']
                if key in missing:
                    source = {k: record[k] for k in ('source', 'announcement_id', 'disclosure_date', 'title', 'url')}
                    recovered[key][source['url']] = source
        jobs = [{'stock_code': c, 'fiscal_year': y,
                 'candidates': sorted(sources.values(), key=lambda r: (r['disclosure_date'], r['source'] == 'cninfo'), reverse=True)}
                for (c, y), sources in sorted(recovered.items())]
        supplement_rows = list(pool.map(lambda job: get_pdf(root, job), jobs))
    atomic_json(data / 'supplemental_catalog.json', jobs)
    write_csv(data / 'supplemental_downloads.csv', supplement_rows)
    print('Supplement downloads', dict(Counter(r['status'] for r in supplement_rows)), flush=True)
    verified = {(r['stock_code'], r['fiscal_year']) for r in supplement_rows if r['status'] == 'downloaded'}
    gaps = []
    for code, year in sorted(missing - verified):
        listed = dates.get(code, '')
        explanation = 'listing_after_fiscal_year' if listed and listed > f'{year}-12-31' else 'annual_report_unresolved'
        gaps.append({'stock_code': code, 'fiscal_year': year, 'listing_date': listed, 'status': explanation})
    write_csv(data / 'unresolved_reports.csv', gaps)
    print('Remaining original catalog gaps', dict(Counter(row['status'] for row in gaps)), flush=True)
    manifest = data / 'download_manifest.csv'
    while not manifest.is_file():
        time.sleep(10)
    supplemental = {(r['stock_code'], r['fiscal_year']): r for r in supplement_rows}
    with manifest.open(encoding='utf-8-sig', newline='') as file:
        raw = list(csv.DictReader(file))
    joined = [supplemental.get((r['stock_code'], int(r['fiscal_year'])), r) if r['status'] == 'unresolved_report' else r for r in raw]
    assert len(joined) == 8000
    write_csv(manifest, joined)
    counts = Counter(row['status'] for row in joined)
    progress = json.loads((data / 'download_progress.json').read_text(encoding='utf-8'))
    progress.update(counts=dict(counts), bytes=sum(int(row['bytes']) for row in joined), catalog_supplement=len(verified))
    atomic_json(data / 'download_progress.json', progress)
    pending.unlink()
    print('FINAL DOWNLOAD COVERAGE', dict(counts), flush=True)


if __name__ == '__main__':
    main()
