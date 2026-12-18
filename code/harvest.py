"""Resolve official annual-report PDFs for a fixed CSI 2000 basket and cache them."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date, datetime, timedelta
import hashlib
import html
import json
import math
from pathlib import Path
import random
import re
import threading
import time

import requests
import xlrd


YEARS = (2022, 2023, 2024, 2025)
CNINFO = 'https://www.cninfo.com.cn/new/hisAnnouncement/query'
EASTMONEY = 'https://np-anotice-stock.eastmoney.com/api/security/ann'
YEAR_PATTERN = re.compile(r'(20\d{2})(?:年)?(?:年度报告|年报(?:报告)?)')
EXCLUDED = re.compile(r'摘要|英文|英语|english|取消|提示性公告|更正公告|更正说明|补充公告|补充说明|问询|回复|审核|审议|全文披露|披露公告|无法|延期|关于|董事会|监事会', re.I)
TAG = re.compile(r'<[^>]*>')
LOCAL = threading.local()


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def session():
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
        LOCAL.session.headers['User-Agent'] = 'QuantSim course corpus (public annual reports)'
    return LOCAL.session


def request_json(method, url, **params):
    for attempt in range(5):
        try:
            response = session().request(method, url, timeout=(10, 24), **params)
            response.raise_for_status()
            value = response.json()
            if not isinstance(value, dict):
                raise ValueError('unexpected JSON document')
            return value
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(1.5 * (2 ** attempt) + random.random())


def load_basket(path):
    sheet = xlrd.open_workbook(str(path)).sheet_by_index(0)
    basket = []
    for i in range(1, sheet.nrows):
        day, index, _, _, code, name, _, exchange, _ = sheet.row_values(i)
        assert index == '932000' and re.fullmatch(r'\d{6}', code), (i, index, code)
        basket.append({'snapshot': day, 'stock_code': code, 'name': name, 'exchange': exchange})
    assert len(basket) == len({r['stock_code'] for r in basket}) == 2000
    assert len({r['snapshot'] for r in basket}) == 1
    return basket


def accepted(title, disclosure):
    title = TAG.sub('', html.unescape(title))
    title = re.sub(r'\s+', '', title)
    match_text = re.sub(r'[-_—]', '', title)
    match = YEAR_PATTERN.search(match_text)
    if not match:
        return None, title
    year = int(match[1])
    if year not in YEARS or int(disclosure[:4]) <= year:
        return None, title
    if EXCLUDED.search(match_text[match.start():]) or re.search(r'关于.*' + str(year), match_text[:match.end()]):
        return None, title
    tail = re.sub(r'[（）()【】\[\]：:《》·]', '', match_text[match.end():])
    if tail and not re.fullmatch(r'(?:全文|合并报告|修订后?|修订版|修订稿|更新后?|更新版|更正后?|更正版|修正后?|修正版|完整版|修订|修改后|补充后|重新披露|二次修订|三次修订|披露版|调整后)+', tail):
        return None, title
    return year, title


def cninfo_query(first, last, page):
    return request_json('POST', CNINFO, headers={'Referer': 'https://www.cninfo.com.cn/'}, data={
        'pageNum': page, 'pageSize': 30, 'tabName': 'fulltext', 'column': 'szse',
        'category': 'category_ndbg_szsh;', 'seDate': f'{first}~{last}', 'searchkey': '',
    })


def cninfo_period(job):
    first, last, cache = job
    path = cache / f'{first}_{last}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    response = cninfo_query(first, last, 1)
    rows = list(response.get('announcements') or [])
    total = response['totalRecordNum']
    if total > 850 and first < last:
        middle = first + (last - first) // 2
        return cninfo_period((first, middle, cache)) + cninfo_period((middle + timedelta(days=1), last, cache))
    if total and not rows:
        raise ValueError(f'No result rows for a nonempty CNINFO search {first} to {last}')
    for page in range(2, math.ceil(total / 30) + 1):
        rows.extend(cninfo_query(first, last, page).get('announcements') or [])
    unique = {r['announcementId']: r for r in rows}
    if len(unique) < total * .995:
        raise ValueError(f'Incomplete CNINFO pagination {first} to {last}: {len(unique)}/{total}')
    result = list(unique.values())
    atomic_json(path, result)
    return result


def cn_candidate(row):
    file = row.get('adjunctUrl', '')
    if not file or not file.lower().endswith('.pdf'):
        return None, None
    day = file.split('/')[1]
    if not re.fullmatch(r'20\d\d-\d\d-\d\d', day):
        return None, None
    year, title = accepted(row.get('announcementTitle', ''), day)
    if year is None:
        return None, None
    return (row['secCode'], year), {'source': 'cninfo', 'announcement_id': row['announcementId'],
                                   'disclosure_date': day, 'title': title, 'url': f'https://static.cninfo.com.cn/{file}'}


def em_batch(job):
    codes, last, cache = job
    path = cache / f'{codes[0]}_{codes[-1]}.json'
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8'))
    params = {'sr': -1, 'page_size': 100, 'ann_type': 'A', 'client_source': 'web', 'f_node': 1, 's_node': 1,
              'stock_list': ','.join(codes), 'begin_time': '2023-01-01', 'end_time': str(last)}
    page = 1
    rows = []
    while True:
        data = request_json('GET', EASTMONEY, params={**params, 'page_index': page}).get('data') or {}
        batch = data.get('list') or []
        rows.extend(batch)
        if page * 100 >= data.get('total_hits', 0):
            break
        if not batch:
            raise ValueError(f'Incomplete Eastmoney search for {codes}')
        page += 1
    atomic_json(path, rows)
    return rows


def em_candidates(row):
    year, title = accepted(row.get('title_ch') or row.get('title', ''), row['notice_date'])
    if year is None or not any(col.get('column_name') == '年度报告全文' for col in row.get('columns', [])):
        return
    for code in row.get('codes', []):
        art = row['art_code']
        yield (code['stock_code'], year), {'source': 'eastmoney', 'announcement_id': art,
                                         'disclosure_date': row['notice_date'][:10], 'title': title,
                                         'url': f'https://pdf.dfcfw.com/pdf/H2_{art}_1.pdf'}


def write_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def build_catalog(root, basket, workers, last):
    base = root / 'data'
    cache = base / 'metadata_cache'
    cache.mkdir(exist_ok=True)
    companies = {r['stock_code'] for r in basket}
    wanted = {(code, year) for code in companies for year in YEARS}
    candidates = defaultdict(dict)
    # Date partitions include revisions and delayed filings for the full observation window.
    start, jobs = date(2023, 1, 1), []
    while start <= last:
        end = min(start + timedelta(days=13), last)
        jobs.append((start, end, cache))
        start = end + timedelta(days=1)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(cninfo_period, job): job for job in jobs}
        for index, task in enumerate(as_completed(tasks), 1):
            try:
                for row in task.result():
                    if row.get('secCode') not in companies:
                        continue
                    key, record = cn_candidate(row)
                    if key in wanted:
                        candidates[key][record['url']] = record
            except Exception as exc:
                failure = (*map(str, tasks[task][:2]), str(exc)[:550])
                failures.append(failure)
                print('CATALOG RETRY NEEDED', failure, flush=True)
            if index % 10 == 0 or index == len(jobs):
                print(f'CNINFO {index}/{len(jobs)} intervals, {len(candidates)} distinct company-years', flush=True)
        missing_codes = sorted({code for code, _ in wanted - candidates.keys()})
        fallback = [missing_codes[i:i + 26] for i in range(0, len(missing_codes), 26)]
        em = {pool.submit(em_batch, (codes, last, cache)): codes for codes in fallback}
        for task in as_completed(em):
            try:
                for row in task.result():
                    for key, record in em_candidates(row):
                        if key in wanted:
                            candidates[key][record['url']] = record
            except Exception as exc:
                failures.append((','.join(em[task]), 'Eastmoney', str(exc)[:550]))
    assets = []
    for code, year in sorted(wanted, key=lambda k: (k[1], k[0])):
        found = sorted(candidates[code, year].values(),
                       key=lambda r: (r['disclosure_date'], r['source'] == 'cninfo', r['announcement_id']), reverse=True)
        assets.append({'stock_code': code, 'fiscal_year': year, 'candidates': found})
    atomic_json(base / 'catalog.json', assets)
    atomic_json(base / 'catalog_failures.json', failures)
    print('CATALOG', dict(Counter(r['fiscal_year'] for r in assets if r['candidates'])), 'errors', len(failures), flush=True)
    return assets


def get_pdf(root, job):
    code, year, candidates = (job[k] for k in ('stock_code', 'fiscal_year', 'candidates'))
    result = {'stock_code': code, 'fiscal_year': year, 'status': 'unresolved_report', 'path': '', 'sha256': '', 'bytes': 0,
              'source': '', 'announcement_id': '', 'disclosure_date': '', 'title': '', 'url': '', 'error': ''}
    if not candidates:
        return result
    folder = root / 'pdf' / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    pdf = folder / f'{code}.pdf'
    done = folder / f'{code}.json'
    temporary = pdf.with_suffix('.part')
    if done.is_file() and pdf.is_file():
        cached = json.loads(done.read_text(encoding='utf-8'))
        if cached['bytes'] == pdf.stat().st_size:
            return cached
    for candidate in candidates:
        for attempt in range(3):
            try:
                with session().get(candidate['url'], timeout=(10, 38), stream=True) as response:
                    response.raise_for_status()
                    chunks = response.iter_content(256 * 1024)
                    first = next(chunks, b'')
                    if b'%PDF-' not in first[:1024]:
                        raise ValueError('response does not contain a PDF header')
                    digest = hashlib.sha256(first)
                    with temporary.open('wb') as file:
                        file.write(first)
                        for chunk in chunks:
                            file.write(chunk)
                            digest.update(chunk)
                    length = response.headers.get('Content-Length')
                    if length and not response.headers.get('Content-Encoding') and temporary.stat().st_size != int(length):
                        raise ValueError('Content-Length does not match download')
                    with temporary.open('rb') as file:
                        file.seek(max(0, temporary.stat().st_size - 8192))
                        if b'%%EOF' not in file.read():
                            raise ValueError('PDF end marker is absent')
                temporary.replace(pdf)
                result.update(candidate, status='downloaded', path=str(pdf.relative_to(root)), sha256=digest.hexdigest(),
                              bytes=pdf.stat().st_size, error='')
                atomic_json(done, result)
                return result
            except (requests.RequestException, OSError, ValueError) as exc:
                temporary.unlink(missing_ok=True)
                result.update(candidate, status='download_failed', error=str(exc)[:420])
                if attempt < 2:
                    time.sleep((1 << attempt) + random.random())
    return result


def download(root, assets, workers):
    rows, counts = [], Counter()
    started = time.monotonic()
    byte_count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, future in enumerate(as_completed([pool.submit(get_pdf, root, item) for item in assets]), 1):
            row = future.result()
            rows.append(row)
            counts[row['status']] += 1
            byte_count += row['bytes']
            if index == len(assets) or index % 50 == 0:
                progress = {'state': 'finished' if index == len(assets) else 'running', 'completed': index, 'total': len(assets),
                            'counts': dict(counts), 'bytes': byte_count, 'seconds': round(time.monotonic() - started, 1)}
                atomic_json(root / 'data' / 'download_progress.json', progress)
                print(json.dumps(progress), flush=True)
    write_csv(root / 'data' / 'download_manifest.csv', sorted(rows, key=lambda r: (r['fiscal_year'], r['stock_code'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--catalog-workers', type=int, default=8)
    parser.add_argument('--download-workers', type=int, default=20)
    parser.add_argument('--refresh-catalog', action='store_true')
    parser.add_argument('--as-of', type=date.fromisoformat, default=date(2026, 12, 17))
    args = parser.parse_args()
    root = args.root.resolve()
    basket = load_basket(root / 'data' / '932000cons.xls')
    write_csv(root / 'data' / 'constituents.csv', basket)
    print('Verified CSI 2000 constituent snapshot', basket[0]['snapshot'], 'companies', len(basket), flush=True)
    manifest = root / 'data' / 'catalog.json'
    assets = json.loads(manifest.read_text()) if manifest.is_file() and not args.refresh_catalog else build_catalog(root, basket, args.catalog_workers, args.as_of)
    download(root, assets, args.download_workers)


if __name__ == '__main__':
    main()
