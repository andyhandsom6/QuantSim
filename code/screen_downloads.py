"""Screen annual-report covers and repair mislabeled summary attachments."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import shutil

import pymupdf

from harvest import atomic_json, get_pdf, write_csv


SUMMARY = re.compile(r'20\d{2}年(?:年)?度报告摘要')


def examine(path):
    try:
        with pymupdf.open(path) as pdf:
            cover = re.sub(r'\s+', '', pdf[0].get_text())
            if SUMMARY.search(cover[:600]):
                return 'annual_report_summary', len(pdf)
            if len(pdf) < 30:
                return 'short_pdf_check', len(pdf)
            return '', len(pdf)
    except Exception as exc:
        return str(exc)[:400], 0


def main():
    root = Path.cwd()
    data = root / 'data'
    manifest = data / 'download_manifest.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    catalog = {(r['stock_code'], r['fiscal_year']): r['candidates'] for r in json.loads((data / 'catalog.json').read_text())}
    checks = [r for r in rows if r['status'] == 'downloaded']
    changed, flagged = [], []
    staging = data / 'source_checks'
    staging.mkdir(exist_ok=True)
    rejected = data / 'rejected_attachments'
    rejected.mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        for index, (row, (reason, pages)) in enumerate(zip(checks, pool.map(lambda r: examine(root / r['path']), checks)), 1):
            if reason:
                code, year = row['stock_code'], int(row['fiscal_year'])
                original_reason = reason
                for attempt, source in enumerate(catalog.get((code, year), []), 1):
                    if source['url'] == row['url']:
                        continue
                    trial = staging / f'{code}-{year}-{attempt}'
                    record = get_pdf(trial, {'stock_code': code, 'fiscal_year': year, 'candidates': [source]})
                    if record['status'] != 'downloaded' or examine(trial / record['path'])[0]:
                        continue
                    original_path = root / row['path']
                    name = f'{code}-{year}-{row["announcement_id"]}'
                    shutil.copy2(original_path, rejected / f'{name}.pdf')
                    shutil.copy2(original_path.with_suffix('.json'), rejected / f'{name}.json')
                    (trial / record['path']).replace(original_path)
                    atomic_json(original_path.with_suffix('.json'), record)
                    changed.append({**row, 'replacement_announcement_id': record['announcement_id'], 'reason': original_reason})
                    row.update(record)
                    reason = ''
                    break
                if reason:
                    flagged.append({**row, 'cover_review': reason, 'pdf_pages': pages})
            if index % 500 == 0 or index == len(checks):
                print('Verified cover files', index, '/', len(checks), 'replacements', len(changed), 'review', len(flagged), flush=True)
    write_csv(data / 'source_replacements.csv', changed)
    write_csv(data / 'source_cover_review.csv', flagged)
    if changed:
        write_csv(manifest, rows)
        delta = json.loads((data / 'download_progress.json').read_text())
        delta['bytes'] = sum(int(r['bytes']) for r in rows)
        atomic_json(data / 'download_progress.json', delta)
    print('PDF cover screening', dict(Counter(r['cover_review'] for r in flagged)), 'replaced', len(changed), flush=True)


if __name__ == '__main__':
    main()
