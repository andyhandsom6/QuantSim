"""Extract the MD&A range of verified annual-report PDFs and OCR sparse pages."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
import unicodedata


SECTION = r'(?:第[一二三四五六七八九十百〇0-9]+(?:节|章|部分)|[三四五六七34567][、.])'
START = re.compile(SECTION + r'?(?:管理层讨论[与和及]分析|经营情况讨论[与和及]分析|经营情况的讨论与分析|'
                            r'经营管理研讨与分析|会计数据[、,]经营情况[和与及]管理层分析)$')
END = re.compile(r'第[一二三四五六七八九十百〇0-9]+(?:节|章|部分)'
                 r'(?:公司治理|环境[与和及]社会责任|重要事项|重大事件|重大事项|股份变动[及与]股东情况|财务报告|董事会报告).{0,24}$')
PLAIN_END = re.compile(r'(?:公司治理(?:[、环境和与及社会责任信息]*)?|环境与社会责任|重要事项|股份变动及股东情况)$')
NUMBER = re.compile(r'[\u3400-\u9fff0-9]')
CJK = re.compile(r'[\u3400-\u9fff]')
CJK_GAP = re.compile(r'(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])')
TABLE = re.compile(r'^\|[:| -]+\|$', re.M)
PAGENUM = re.compile(r'(\d+)\s*/\s*(\d+)')
ROOT = None
OCR = None


SCHEMA = '''
CREATE TABLE IF NOT EXISTS reports (
    stock_code TEXT NOT NULL, fiscal_year INTEGER NOT NULL, status TEXT NOT NULL,
    pdf_sha256 TEXT NOT NULL, pdf_path TEXT NOT NULL, source_url TEXT NOT NULL,
    disclosure_date TEXT NOT NULL, announcement_title TEXT NOT NULL, pdf_total_pages INTEGER,
    first_pdf_page INTEGER, last_pdf_page INTEGER, boundary_method TEXT NOT NULL,
    ocr_pages INTEGER NOT NULL, table_pages INTEGER NOT NULL, review_pages INTEGER NOT NULL,
    error TEXT NOT NULL, PRIMARY KEY (stock_code, fiscal_year)
);
CREATE TABLE IF NOT EXISTS pages (
    stock_code TEXT NOT NULL, fiscal_year INTEGER NOT NULL, pdf_page INTEGER NOT NULL,
    output_method TEXT NOT NULL, markdown TEXT NOT NULL, contains_table INTEGER NOT NULL,
    ocr_attempted INTEGER NOT NULL, ocr_confidence REAL, ocr_regions_json TEXT, review_reason TEXT NOT NULL,
    PRIMARY KEY (stock_code, fiscal_year, pdf_page),
    FOREIGN KEY (stock_code, fiscal_year) REFERENCES reports (stock_code, fiscal_year)
);
'''


def initialize(root, use_gpu=None):
    import onnxruntime

    original = onnxruntime.InferenceSession.__init__
    gpu = (os.environ.get('MDA_CUDA') == '1') if use_gpu is None else use_gpu
    if gpu and 'CUDAExecutionProvider' not in onnxruntime.get_available_providers():
        raise RuntimeError('ONNX Runtime CUDA execution provider is unavailable')

    def single_thread(self, path_or_bytes, sess_options=None, *args, **kwargs):
        options = sess_options if sess_options is not None else onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.add_session_config_entry('session.inter_op.allow_spinning', '0')
        if gpu and not args:
            kwargs['providers'] = [('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'DEFAULT',
                                                            'cudnn_conv_use_max_workspace': '0'}),
                                   'CPUExecutionProvider']
        elif not args:
            kwargs['providers'] = ['CPUExecutionProvider']
        original(self, path_or_bytes, options, *args, **kwargs)
        if gpu and not args and 'CUDAExecutionProvider' not in self.get_providers():
            raise RuntimeError('ONNX Runtime fell back to CPU while initializing a CUDA session')

    onnxruntime.InferenceSession.__init__ = single_thread
    global ROOT, fitz, pymupdf4llm, np
    ROOT = root
    import numpy as np
    import pymupdf as fitz
    import pymupdf4llm


def compact(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).strip('·•:：')


def native_lines(page):
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    result = []
    for block in page.get_text('dict', flags=flags)['blocks']:
        for line in block.get('lines', []):
            text = ''.join(span['text'] for span in line['spans']).strip()
            if text:
                rect = line['bbox']
                result.append((text, rect[0], rect[1], rect[2], rect[3], 1.0))
    return result


def ocr_lines(page, clip=None):
    from rapidocr_onnxruntime import RapidOCR

    global OCR
    if OCR is None:
        OCR = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    area = clip if clip is not None else page.rect
    scale = min(2.6, 2250 / max(area.width, area.height))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=area, colorspace=fitz.csRGB, alpha=False)
    array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)[:, :, ::-1].copy()
    result, _ = OCR(array, use_det=True, use_cls=True, use_rec=True)
    rows = []
    for box, text, confidence in result or []:
        xs, ys = zip(*box)
        points = ((min(xs) + pix.x) / scale, (min(ys) + pix.y) / scale,
                  (max(xs) + pix.x) / scale, (max(ys) + pix.y) / scale)
        if text.strip():
            rows.append((text, *points, float(confidence)))
    return rows


def chapter_heading(lines, kind, allow_unlabelled=False):
    texts = [compact(row[0]) for row in lines]
    if any(re.fullmatch(r'目录|CONTENTS', t, re.I) for t in texts) and sum(bool(re.match(SECTION, t)) for t in texts) >= 2:
        return None
    joined = [(text, *line[1:]) for text, line in zip(texts, lines)]
    for i, left in enumerate(joined[:-1]):
        right = joined[i + 1]
        horizontal = abs(left[2] - right[2]) <= 8 and 0 <= right[1] - left[3] <= 90
        vertical = abs(left[1] - right[1]) <= 15 and 0 < right[2] - left[2] <= 55
        if re.fullmatch(SECTION, left[0]) and (horizontal or vertical):
            joined.append((left[0] + right[0], left[1], min(left[2], right[2]), right[3], max(left[4], right[4]), min(left[5], right[5])))
        elif (left[0] in ('管理层讨论', '经营情况讨论') and right[0] in ('与分析', '和分析')
              and abs(left[1] - right[1]) <= 40 and 0 <= right[2] - left[2] <= 45):
            joined.append((left[0] + right[0], left[1], left[2], max(left[3], right[3]), right[4], min(left[5], right[5])))
    expression = START if kind == 'start' else END
    for text, x, y, _, _, _ in sorted(joined, key=lambda row: (row[2], row[1])):
        if expression.fullmatch(text) or (kind == 'end' and allow_unlabelled and PLAIN_END.fullmatch(text)):
            return x, y
    return None


def outline_hints(pdf):
    items = pdf.get_toc()
    for i, (level, label, page) in enumerate(items):
        if not START.fullmatch(compact(label)) or not 2 <= page <= len(pdf):
            continue
        for next_level, next_label, next_page in items[i + 1:]:
            if next_level <= level and page < next_page <= len(pdf):
                if END.fullmatch(compact(next_label)) or PLAIN_END.fullmatch(compact(next_label)):
                    return page, next_page
        return page, None
    return None, None


def find_bounds(pdf, native, recognized):
    likely_first, likely_end = outline_hints(pdf)

    def inspect(page, kind, use_ocr=False, allow_unlabelled=False, force_ocr=False):
        if page not in native:
            native[page] = native_lines(pdf[page - 1])
        lines = native[page]
        if use_ocr:
            if not force_ocr and len(CJK.findall(''.join(line[0] for line in lines))) >= 100:
                return None
            if page not in recognized:
                recognized[page] = ocr_lines(pdf[page - 1])
            lines = recognized[page]
        heading = chapter_heading(lines, kind, allow_unlabelled)
        return (page, *heading, 'ocr_heading' if use_ocr else 'native_heading') if heading else None

    def pick(pages, kind, use_ocr=False, unlabelled=False):
        for page in pages:
            result = inspect(page, kind, use_ocr, unlabelled)
            if result:
                return result
        return None

    start = inspect(likely_first, 'start') if likely_first else None
    if start is None:
        start = pick(range(3, min(65, len(pdf)) + 1), 'start')
    if start is None and likely_first:
        start = inspect(likely_first, 'start', use_ocr=True) or (likely_first, 0, 0, 'outline_only')
    if start is None:
        for page, lines in sorted(native.items()):
            if page >= 5 and any(compact(line[0]) in ('管理层讨论', '经营情况讨论', '讨论与分析') for line in lines):
                start = inspect(page, 'start', use_ocr=True, force_ocr=True)
                if start:
                    break
    if start is None:
        start = pick(range(3, min(50, len(pdf)) + 1), 'start', use_ocr=True)
    if start is None:
        raise ValueError('MD&A heading not identified')
    first = start[0]
    stop = inspect(likely_end, 'end', allow_unlabelled=True) if likely_end and likely_end > first else None
    if stop is None:
        stop = pick(range(first + 1, min(first + 155, len(pdf)) + 1), 'end')
    if stop is None and likely_end and likely_end > first:
        stop = inspect(likely_end, 'end', use_ocr=True, allow_unlabelled=True) or (likely_end, 0, 0, 'outline_only')
    if stop is None:
        stop = pick(range(first + 1, min(first + 130, len(pdf)) + 1), 'end', use_ocr=True)
    if stop is None or stop[0] <= first:
        raise ValueError('Next MD&A section heading not identified')
    return start, stop


def get_clip(page, n, start, stop):
    rect = fitz.Rect(page.rect)
    if n == start[0] and start[2] > 2:
        rect.y0 = max(rect.y0, start[2] - 2)
        if rect.width > page.rect.height * 1.18 and start[1] > page.rect.width * .5:
            rect.x0 = page.rect.width / 2
    if n == stop[0]:
        if rect.width > page.rect.height * 1.18 and stop[1] > page.rect.width * .5:
            rect.x1 = page.rect.width / 2
        else:
            rect.y1 = min(rect.y1, max(0, stop[2] - 2))
    return rect


def clean(text, page_number, total):
    lines = []
    for line in text.splitlines():
        number = PAGENUM.fullmatch(line.replace('**', '').strip())
        if number and int(number[2]) == total and abs(int(number[1]) - page_number) <= 1:
            continue
        lines.append(line)
    return CJK_GAP.sub('', '\n'.join(lines)).strip()


def layout_text(pdf, pages):
    return pymupdf4llm.to_markdown(pdf, pages=pages, page_chunks=True, use_ocr=False,
                                   header=False, footer=False, show_progress=False)


def native_markdown(path, clip, number):
    with fitz.open(path) as pdf:
        page = pdf[number - 1]
        if page.rotation:
            raise ValueError('rotated page boundary')
        box = page.cropbox
        page.set_cropbox(fitz.Rect(box.x0 + clip.x0, box.y0 + clip.y0, box.x0 + clip.x1, box.y0 + clip.y1))
        return layout_text(pdf, [number - 1])[0]['text']


def process_report(item):
    code, year, sha, file, url, day, title = (item[k] for k in (
        'stock_code', 'fiscal_year', 'sha256', 'path', 'url', 'disclosure_date', 'title'))
    path = ROOT / file
    base = code, year
    source = sha, file, url, day, title
    total = None
    try:
        with path.open('rb') as source_file:
            if hashlib.file_digest(source_file, 'sha256').hexdigest() != sha:
                raise ValueError('PDF hash differs from recorded download')
        with fitz.open(path) as pdf:
            total = len(pdf)
            native, recognized = {}, {}
            override_file = ROOT / 'data' / 'boundary_overrides.json'
            overrides = json.loads(override_file.read_text(encoding='utf-8')) if override_file.is_file() else {}
            override = overrides.get(f'{code}-{year}')
            force_ocr = False
            if override and override['sha256'] == sha:
                force_ocr = override.get('force_ocr', False)
                method = 'verified_ocr_heading' if force_ocr else 'verified_heading'
                start = (*override['start'], method)
                stop = (*override['stop'], method)
            else:
                start, stop = find_bounds(pdf, native, recognized)
            numbers = list(range(start[0], stop[0] + 1))
            clips = {n: get_clip(pdf[n - 1], n, start, stop) for n in (start[0], stop[0])}
            end = clips[stop[0]]
            visible = recognized.get(stop[0], native.get(stop[0], []))
            prior_text = any(y >= 45 and end.contains(fitz.Point((x + x1) / 2, (y + y1) / 2))
                             and len(NUMBER.findall(text)) >= 7 for text, x, y, x1, y1, _ in visible)
            if end.height < 30 or end.width < 50 or (end.height < 120 and not prior_text):
                numbers.pop()
            if clips[start[0]].height < 15 or not numbers:
                raise ValueError('Invalid MD&A crop')
            originals, attempts, markdown, problems = {}, {}, {}, {}
            for n in numbers:
                page = pdf[n - 1]
                clip = clips.get(n, page.rect)
                body = page.get_text('text', clip=clip).strip()
                originals[n] = body
                scarce_text = len(CJK.findall(body)) < 45
                needs_ocr = force_ocr or scarce_text and (len(NUMBER.findall(body)) < 10 or any(
                    (fitz.Rect(image['bbox']) & clip).get_area() >= clip.get_area() * .25
                    for image in page.get_image_info()))
                if needs_ocr:
                    try:
                        if n not in recognized:
                            recognized[n] = ocr_lines(page, clip)
                        attempts[n] = [line for line in recognized[n]
                                       if clip.contains(fitz.Point((line[1] + line[3]) / 2, (line[2] + line[4]) / 2))]
                    except Exception as exc:
                        attempts[n] = []
                        problems[n] = f'ocr_error: {exc}'[:350]
            native_pages = [n for n in numbers if not force_ocr and n not in clips and len(NUMBER.findall(originals[n])) >= 20]
            if native_pages:
                try:
                    outputs = layout_text(pdf, [n - 1 for n in native_pages])
                    markdown.update((n, r['text']) for n, r in zip(native_pages, outputs, strict=True))
                except Exception:
                    for n in native_pages:
                        try:
                            markdown[n] = layout_text(pdf, [n - 1])[0]['text']
                        except Exception as exc:
                            problems[n] = f'layout_error: {exc}'[:350]
            for n in clips.keys() & set(numbers):
                if not force_ocr and len(NUMBER.findall(originals[n])) >= 20:
                    try:
                        markdown[n] = native_markdown(path, clips[n], n)
                    except Exception as exc:
                        problems[n] = f'crop_layout_error: {exc}'[:350]
            rows = []
            for n in numbers:
                old = originals[n]
                decoded = clean(markdown.get(n, ''), n, total)
                count = len(NUMBER.findall(old))
                layout_count = len(NUMBER.findall(decoded))
                method, text, reason = 'layout', decoded, problems.get(n, '')
                ocr_page = attempts.get(n, [])
                ocr_text = '\n'.join(line[0] for line in ocr_page)
                available = len(NUMBER.findall(ocr_text))
                confidence = sum(x[5] for x in ocr_page) / len(ocr_page) if ocr_page else None
                if available >= (20 if force_ocr else max(20, count * 1.15, layout_count * 1.05)):
                    method, text = 'ocr', clean(ocr_text, n, total)
                    if confidence is not None and confidence < .80:
                        reason = 'ocr_low_confidence'
                elif layout_count < max(15, count * .55):
                    method, text = ('native_fallback', clean(old, n, total)) if old else ('empty', '')
                    reason = reason or ('no_text_recovered' if not text else 'low_layout_coverage')
                if any(x[3] == 'outline_only' for x in (start, stop)) and n in (numbers[0], numbers[-1]):
                    reason = reason or 'outline_boundary_check'
                table = int(method == 'layout' and bool(TABLE.search(text)))
                regions = json.dumps(ocr_page, ensure_ascii=False, separators=(',', ':')) if ocr_page else None
                rows.append((*base, n, method, text, table, int(n in attempts), confidence, regions, reason))
            boundary = f'{start[3]}/{stop[3]}'
            result = (*base, 'processed', *source, total, numbers[0], numbers[-1], boundary,
                      sum(r[3] == 'ocr' for r in rows), sum(r[5] for r in rows), sum(bool(r[-1]) for r in rows), '')
            return result, rows
    except Exception as exc:
        return (*base, 'review_report', *source, total, None, None, '', 0, 0, 0, str(exc)[:550]), []


def progress(db, root, started, state):
    reports = dict(db.execute('SELECT status,count(*) FROM reports GROUP BY status'))
    pages, ocr, attempted, tables, flagged = db.execute('''SELECT count(*), sum(output_method='ocr'), sum(ocr_attempted),
                                                                   sum(contains_table), sum(review_reason!='') FROM pages''').fetchone()
    result = dict(state=state, reports=reports, pages=pages, ocr=ocr or 0, attempted=attempted or 0, tables=tables or 0,
                  flagged=flagged or 0, elapsed_seconds=round(time.monotonic() - started, 1))
    path = root / 'data' / 'extraction_progress.json'
    path.with_suffix('.tmp').write_text(json.dumps(result, indent=2) + '\n')
    path.with_suffix('.tmp').replace(path)
    print(json.dumps(result), flush=True)


def export_csv(db, path, query):
    rows = db.execute(query)
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([c[0] for c in rows.description])
        writer.writerows(rows)


def run(root, workers, gpu_workers, follow, retry):
    data = root / 'data'
    manifests = data / 'download_manifest.csv'
    began = time.monotonic()
    with sqlite3.connect(data / 'CSI2000-MDA-2022-2025.sqlite3') as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA synchronous=NORMAL')
        db.executescript(SCHEMA)
        expected_sha = {}
        if manifests.is_file():
            with manifests.open(encoding='utf-8-sig', newline='') as file:
                expected_sha = {(r['stock_code'], int(r['fiscal_year'])): r['sha256']
                                for r in csv.DictReader(file) if r['status'] == 'downloaded'}
        existing = {(code, year) for code, year, status, sha in db.execute('SELECT stock_code,fiscal_year,status,pdf_sha256 FROM reports')
                    if (status == 'processed' or not retry) and sha == expected_sha.get((code, year), sha)}
        known = set(existing)
        jobs = {}
        last = 0
        capacity = {False: workers}
        if gpu_workers:
            capacity[True] = gpu_workers
        with ExitStack() as stack:
            pools = {gpu: stack.enter_context(ProcessPoolExecutor(max_workers=n, initializer=initialize, initargs=(root, gpu)))
                     for gpu, n in capacity.items()}
            while True:
                if len(jobs) < sum(capacity.values()):
                    running = Counter(jobs.values())
                    for path in sorted((root / 'pdf').glob('*/*.json')):
                        year, code = int(path.parent.name), path.stem
                        if (code, year) not in known:
                            job = json.loads(path.read_text(encoding='utf-8'))
                            known.add((code, year))
                            gpu = min(pools, key=lambda engine: running[engine] / capacity[engine])
                            jobs[pools[gpu].submit(process_report, job)] = gpu
                            running[gpu] += 1
                            if len(jobs) >= sum(capacity.values()) * 2:
                                break
                if jobs:
                    done, _ = wait(jobs, timeout=2, return_when=FIRST_COMPLETED)
                    for job in done:
                        jobs.pop(job)
                        report, pages = job.result()
                        with db:
                            db.execute('DELETE FROM pages WHERE stock_code=? AND fiscal_year=?', report[:2])
                            db.execute('INSERT OR REPLACE INTO reports VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', report)
                            db.executemany('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?,?)', pages)
                elif (manifests.is_file() and not (data / 'supplement_pending').exists()) or not follow:
                    break
                else:
                    time.sleep(2)
                now = time.monotonic()
                if now - last >= 15:
                    progress(db, root, began, 'running')
                    last = now
        if manifests.is_file():
            with manifests.open(encoding='utf-8-sig', newline='') as file:
                expected = {(r['stock_code'], int(r['fiscal_year'])) for r in csv.DictReader(file) if r['status'] == 'downloaded'}
            recorded = set(db.execute('SELECT stock_code, fiscal_year FROM reports'))
            if expected != recorded:
                raise ValueError(f'Report coverage differs: {len(expected)} downloaded, {len(recorded)} recorded')
        bad = db.execute('''SELECT count(*) FROM reports r WHERE r.status='processed' AND
                            (SELECT count(*) FROM pages p WHERE p.stock_code=r.stock_code AND p.fiscal_year=r.fiscal_year)
                                != r.last_pdf_page-r.first_pdf_page+1''').fetchone()[0]
        if bad or db.execute('PRAGMA integrity_check').fetchone() != ('ok',):
            raise ValueError(f'Extraction database verification failed: {bad} reports')
        export_csv(db, data / 'mda_report_coverage.csv', 'SELECT * FROM reports ORDER BY fiscal_year,stock_code')
        export_csv(db, data / 'mda_page_review.csv', '''SELECT stock_code,fiscal_year,pdf_page,output_method,
                   ocr_confidence,review_reason FROM pages WHERE review_reason!='' ORDER BY fiscal_year,stock_code,pdf_page''')
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.execute('PRAGMA journal_mode=DELETE')
        progress(db, root, began, 'finished')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--gpu-workers', type=int, default=0)
    parser.add_argument('--follow-downloads', action='store_true')
    parser.add_argument('--retry-review', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.gpu_workers < 0:
        parser.error('Specify at least one CPU worker and a nonnegative GPU worker count')
    run(args.root.resolve(), args.workers, args.gpu_workers, args.follow_downloads, args.retry_review)


if __name__ == '__main__':
    main()
