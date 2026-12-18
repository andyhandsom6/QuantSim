"""Reconcile the source file coverage and extracted MD&A database."""

from collections import Counter
import csv
from pathlib import Path
import json
import sqlite3


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify(root):
    data = root / 'data'
    universe = csv_rows(data / 'constituents.csv')
    codes = {r['stock_code'] for r in universe}
    assert len(universe) == len(codes) == 2000
    assert len({r['snapshot'] for r in universe}) == 1
    requested = {(code, year) for code in codes for year in range(2022, 2026)}
    rows = csv_rows(data / 'download_manifest.csv')
    catalog = {(r['stock_code'], int(r['fiscal_year'])): r for r in rows}
    assert len(rows) == len(catalog) == 8000 and catalog.keys() == requested
    downloaded = {key: row for key, row in catalog.items() if row['status'] == 'downloaded'}
    absences = {(r['stock_code'], int(r['fiscal_year'])): r for r in csv_rows(data / 'unresolved_reports.csv')}
    assert {key for key, r in catalog.items() if r['status'] == 'unresolved_report'} == absences.keys()
    before_listing = sum(r['listing_date'] > f'{year}-12-31' for (_, year), r in absences.items())
    for key, row in downloaded.items():
        path = root / row['path']
        assert path.is_file() and path.stat().st_size == int(row['bytes']), key

    db = (data / 'CSI2000-MDA-2022-2025.sqlite3').resolve()
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as conn:
        conn.execute('PRAGMA temp_store=MEMORY')
        assert conn.execute('PRAGMA integrity_check').fetchone() == ('ok',)
        assert conn.execute('PRAGMA foreign_key_check').fetchall() == []
        reports = {(c, y): (sha, url) for c, y, sha, url in conn.execute(
            'SELECT stock_code, fiscal_year, pdf_sha256, source_url FROM reports')}
        assert reports == {key: (value['sha256'], value['url']) for key, value in downloaded.items()}
        errors = conn.execute('''
            SELECT r.stock_code,r.fiscal_year FROM reports r LEFT JOIN pages p USING(stock_code,fiscal_year)
            WHERE r.status='processed' GROUP BY r.stock_code,r.fiscal_year
            HAVING count(p.pdf_page)!=r.last_pdf_page-r.first_pdf_page+1
               OR min(p.pdf_page)!=r.first_pdf_page OR max(p.pdf_page)!=r.last_pdf_page
               OR r.last_pdf_page>r.pdf_total_pages OR r.first_pdf_page<1
               OR r.ocr_pages!=sum(p.output_method='ocr') OR r.table_pages!=sum(p.contains_table)
        ''').fetchall()
        assert not errors, errors[:8]
        assert not conn.execute('''SELECT 1 FROM pages WHERE output_method='ocr' AND
                               (ocr_confidence IS NULL OR ocr_confidence NOT BETWEEN 0 AND 1 OR
                                ocr_attempted!=1 OR markdown='' OR ocr_regions_json IS NULL) LIMIT 1''').fetchone()
        yearly = conn.execute('''SELECT fiscal_year, count(*) downloaded, sum(status='processed') processed,
                                 sum(status='review_report') review_reports, sum(last_pdf_page-first_pdf_page+1) pages,
                                 sum(ocr_pages) ocr_pages, sum(table_pages) table_pages, sum(review_pages) review_pages
                                 FROM reports GROUP BY fiscal_year ORDER BY fiscal_year''').fetchall()
        methods = dict(conn.execute('SELECT output_method,count(*) FROM pages GROUP BY output_method'))
        remaining = conn.execute('SELECT stock_code,fiscal_year,error FROM reports WHERE status!=? ORDER BY fiscal_year,stock_code',
                                 ('processed',)).fetchall()
    output = {
        'basket': '932000', 'basket_date': universe[0]['snapshot'], 'companies': len(codes), 'requested_company_years': len(requested),
        'download_status': dict(Counter(r['status'] for r in rows)), 'unresolved_before_listing': before_listing,
        'pdf_bytes': sum(int(row['bytes']) for row in downloaded.values()), 'database_bytes': db.stat().st_size,
        'yearly_columns': ['year', 'downloaded_pdfs', 'extracted_reports', 'review_reports', 'mda_pages', 'ocr_pages', 'table_pages', 'flagged_pages'],
        'yearly': yearly, 'page_methods': methods, 'reports_requiring_review': remaining,
    }
    (data / 'verification.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    verify(Path.cwd())
