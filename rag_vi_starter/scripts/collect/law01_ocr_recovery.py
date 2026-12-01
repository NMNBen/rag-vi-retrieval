"""Stage official law PDF OCR for manual review; promote only after explicit review.

Place next to collect_official_law01.py in rag_vi_starter/scripts/.
Use --only NUMBER --prepare --approved --user-agent '...'.
OCR drafts are NOT used by build_corpus.py until explicitly accepted.
Use --only NUMBER --accept-reviewed --approved after checking the entire OCR
text against the original PDF; inspect any discrepancies and correct review TXT.
"""
import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urljoin

import requests
try:
    import pymupdf as fitz
except ImportError:
    import fitz

import collect_official_law01 as law

REVIEW = law.SNAP / 'ocr_review'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def get_tessdata(arg):
    candidates = []
    if arg:
        candidates.append(Path(arg).expanduser())
    env = os.environ.get('TESSDATA_PREFIX')
    if env:
        candidates.append(Path(env).expanduser())
    candidates.extend([
        Path(r'C:\Program Files\Tesseract-OCR\tessdata'),
        Path(r'C:\Program Files (x86)\Tesseract-OCR\tessdata'),
        Path('/usr/share/tesseract-ocr/5/tessdata'),
        Path('/usr/local/share/tessdata'),
    ])
    for candidate in candidates:
        for d in [candidate, candidate / 'tessdata']:
            if (d / 'vie.traineddata').is_file() and (d / 'eng.traineddata').is_file():
                return d
    raise ValueError(
        'Cannot locate vie.traineddata and eng.traineddata. '
        'Install Tesseract with Vietnamese + English languages, then '
        'pass --tessdata "C:\\Program Files\\Tesseract-OCR\\tessdata".'
    )


def guarded_request(session, url, limit):
    for _ in range(6):
        law.ensure_url(url)
        with session.get(url, timeout=65, stream=True, allow_redirects=False) as r:
            if r.status_code in (301, 302, 303, 307, 308):
                url = urljoin(url, r.headers.get('Location', ''))
                continue
            if r.status_code in law.STOP_HTTP:
                raise RuntimeError(f'HTTP {r.status_code}; do not retry automatically')
            r.raise_for_status()
            chunks = bytearray()
            for block in r.iter_content(65536):
                chunks.extend(block)
                if len(chunks) > limit:
                    raise ValueError('Downloaded file exceeds safety limit')
            return bytes(chunks), r.headers.get('Content-Type', ''), url
    raise ValueError('Too many redirects')


def save_unchanged(path, data):
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f'Existing snapshot differs; manual review: {path}')
    else:
        path.write_bytes(data)


def get_snapshot(number, user_agent):
    entry = next((x for x in law.DOCUMENTS if x[0] == number), None)
    if not entry:
        raise ValueError('Unknown document number')
    key = law.doc_id(number)
    html_path = REVIEW / f'{key}.html'
    pdf_path = REVIEW / f'{key}.pdf'
    url = law.BASE + '?' + urlencode({'docid': entry[1], 'pageid': 27160})
    if html_path.is_file() and pdf_path.is_file():
        html_data = html_path.read_bytes()
        pdf_data = pdf_path.read_bytes()
    else:
        with requests.Session() as s:
            s.headers.update({'User-Agent': user_agent,
                              'Accept': 'text/html,application/pdf;q=0.9,*/*;q=0.7'})
            html_data, ctype, final_url = guarded_request(s, url, 3 * 1024 * 1024)
            if not html_data.lstrip().startswith((b'<!', b'<html', b'<HTML')) and 'html' not in ctype.lower():
                raise ValueError('Document detail page is not HTML')
            metadata = law.extract_page_metadata(html_data, number)
            time.sleep(1.5)
            pdf_data, _, pdf_final_url = guarded_request(s, metadata['pdf_url'], 35 * 1024 * 1024)
            if not pdf_data.startswith(b'%PDF-'):
                raise ValueError('Downloaded attachment is not PDF')
            save_unchanged(html_path, html_data)
            save_unchanged(pdf_path, pdf_data)
    meta = law.extract_page_metadata(html_data, number)
    return entry, key, url, meta, html_data, pdf_data, html_path, pdf_path


def prepare(number, user_agent, tessdata, dpi):
    key = law.doc_id(number)
    raw_path = law.RAW / f'{key}.json'
    if raw_path.exists():
        print('SKIP: law document already exists:', raw_path)
        return
    text_file = REVIEW / f'{key}.ocr_review.txt'
    manifest_file = REVIEW / f'{key}.ocr_review.json'
    if text_file.exists() or manifest_file.exists():
        print('STOP: OCR review draft already exists. Inspect it, do not overwrite:', text_file)
        return
    entry, key, url, meta, html_data, pdf_bytes, html_path, pdf_path = get_snapshot(number, user_agent)
    with fitz.open(stream=pdf_bytes, filetype='pdf') as pdf:
        if pdf.is_encrypted or not 1 <= pdf.page_count <= 400:
            raise ValueError('PDF encrypted, empty, or too many pages')
        page_count = pdf.page_count
        native_counts = [len(p.get_text('text', sort=True).split()) for p in pdf]
        print('Document:', number)
        print('Official PDF pages:', page_count, '| PDF size (MB):', round(len(pdf_bytes) / 1048576, 2))
        print('Extractable words/page (first 10):', native_counts[:10])
        if sum(native_counts) >= 150:
            print('REVIEW: PDF has extractable words. Existing collector may have rejected for another reason.')
            print('Check text quality and article headings before using OCR.')
        path_tess = get_tessdata(tessdata)
        print('OCR language data:', path_tess)
        print('OCR:', dpi, 'DPI; vie+eng. OCR output will be saved for manual review only.')
        chunks = []
        words = []
        for n, page in enumerate(pdf, 1):
            if native_counts[n - 1] >= 100:
                output = page.get_text('text', sort=True)
                method = 'NATIVE'
            else:
                textpage = page.get_textpage_ocr(language='vie+eng', dpi=dpi, full=True, tessdata=str(path_tess))
                output = page.get_text('text', textpage=textpage, sort=True)
                method = 'OCR'
            output = law.normalize(output)
            chunks.append(output)
            words.append(len(output.split()))
            print(f'  page {n}/{page_count} | {method} | {words[-1]} words')
    combined = law.normalize('\n\n'.join(chunks))
    total = len(combined.split())
    flags = []
    if total < 150:
        flags.append('TOO_SHORT')
    if len(re.findall(r'\bĐiều\s+\d+', combined, flags=re.I)) < 2:
        flags.append('ARTICLE_HEADINGS_FEW_OR_MISSING')
    if combined.count('\ufffd'):
        flags.append('UNICODE_REPLACEMENT_CHARACTERS')
    if min(words) < 10:
        flags.append('AT_LEAST_ONE_PAGE_WITH_LESS_THAN_10_WORDS')
    doc_num = re.sub(r'\s+', '', number).lower()
    if doc_num not in re.sub(r'\s+', '', combined).lower():
        flags.append('DOCUMENT_NUMBER_NOT_VISIBLE_IN_EXTRACTED_TEXT')
    manifest = {
        'number': number, 'doc_id': key,
        'portal_url': url, 'official_pdf_url': meta['pdf_url'],
        'official_page_metadata': meta,
        'pdf_sha256': sha(pdf_bytes), 'html_sha256': sha(html_data),
        'ocr_sha256': sha(combined.encode('utf-8')),
        'pdf_pages': page_count, 'page_word_counts': words,
        'original_extractable_words': sum(native_counts),
        'text_word_count': total,
        'ocr_language': 'vie+eng', 'ocr_dpi': dpi,
        'flags': flags, 'state': 'DRAFT_REQUIRES_MANUAL_REVIEW',
        'prepared_at': datetime.now(timezone.utc).isoformat(),
    }
    save_unchanged(text_file, combined.encode('utf-8'))
    save_unchanged(manifest_file, json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8'))
    print('OCR DRAFT SAVED:', text_file)
    print('SOURCE PDF SAVED:', pdf_path)
    print('Pages:', page_count, '| OCR words:', total, '| Flags:', flags)
    print('NOT IMPORTED INTO data/raw/law. Compare all legal articles, numbers, dates and clauses with PDF before acceptance.')


def accept(number):
    key = law.doc_id(number)
    text_file = REVIEW / f'{key}.ocr_review.txt'
    manifest_file = REVIEW / f'{key}.ocr_review.json'
    pdf_file = REVIEW / f'{key}.pdf'
    html_file = REVIEW / f'{key}.html'
    for p in (text_file, manifest_file, pdf_file, html_file):
        if not p.is_file():
            raise ValueError('Missing review file: ' + str(p))
    m = json.loads(manifest_file.read_text(encoding='utf-8'))
    if m.get('number') != number or m.get('doc_id') != key:
        raise ValueError('Manifest identifies a different document')
    if sha(pdf_file.read_bytes()) != m['pdf_sha256'] or sha(html_file.read_bytes()) != m['html_sha256']:
        raise ValueError('Official source snapshots changed since preparation')
    txt = law.normalize(text_file.read_text(encoding='utf-8'))
    if len(txt.split()) < 150 or len(re.findall(r'\bĐiều\s+\d+', txt, flags=re.I)) < 2:
        raise ValueError('Reviewed OCR text fails minimum length / article structure checks')
    if txt.count('\ufffd'):
        raise ValueError('Reviewed text has Unicode replacement characters')
    metadata = law.extract_page_metadata(html_file.read_bytes(), number)
    raw_path = law.RAW / f'{key}.json'
    if raw_path.exists():
        raise ValueError('Document already exists; will not overwrite: ' + str(raw_path))
    doc = {
        'doc_id': key, 'domain': 'law',
        'title': metadata['summary'] or next(x[2] for x in law.DOCUMENTS if x[0] == number),
        'text': txt, 'source_url': m['portal_url'],
        'source_pdf_url': metadata['pdf_url'],
        'publisher': 'Cổng Thông tin điện tử Chính phủ',
        'license': 'Văn bản quy phạm pháp luật: không thuộc phạm vi bảo hộ quyền tác giả (Điều 15 Luật SHTT); ghi nguồn và tuân thủ điều kiện trang',
        'approved_for_research': True,
        'document_number': metadata['document_number'],
        'issued_date': metadata['issued_date'],
        'effective_date_published': metadata['effective_date_published'],
        'document_type': metadata['document_type'],
        'issuing_authority': metadata['issuing_authority'],
        'legal_status': 'NOT_VERIFIED_FOR_AS_OF_DATE',
        'amendment_status': 'NOT_VERIFIED',
        'legal_as_of_date': None,
        'source_revision': None,
        'downloaded_at': datetime.now(timezone.utc).isoformat(),
        'snapshot_html_sha256': m['html_sha256'],
        'snapshot_pdf_sha256': m['pdf_sha256'],
        'snapshot_text_sha256': sha(txt.encode('utf-8')),
        'pdf_pages': m['pdf_pages'],
        'collection_batch': 'LAW-01',
        'extraction_method': 'OCR_REVIEWED_VIE_ENG',
        'ocr_review_status': 'MANUALLY_REVIEWED_AGAINST_OFFICIAL_PDF',
        'rights_note': 'Official document PDF; OCR transcription manually reviewed. Verify current legal validity separately.',
    }
    law.RAW.mkdir(parents=True, exist_ok=True)
    with raw_path.open('x', encoding='utf-8') as output:
        json.dump(doc, output, ensure_ascii=False, indent=2)
    print('ACCEPTED after explicit user review:', number, '|', len(txt.split()), 'words |', raw_path)
    print('Legal validity remains NOT VERIFIED. Existing law data was not overwritten.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only', required=True, choices=[x[0] for x in law.DOCUMENTS])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare', action='store_true')
    g.add_argument('--accept-reviewed', action='store_true')
    p.add_argument('--approved', action='store_true', help='Confirm source terms reviewed')
    p.add_argument('--user-agent', help='Required with --prepare; descriptive contact')
    p.add_argument('--tessdata', default=None, help='Folder containing vie.traineddata and eng.traineddata')
    p.add_argument('--dpi', type=int, choices=(150, 200, 250, 300), default=200)
    args = p.parse_args()
    if not args.approved:
        p.error('--approved required')
    if args.prepare and (not args.user_agent or '@' not in args.user_agent):
        p.error('--prepare requires --user-agent with contact')
    REVIEW.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        prepare(args.only, args.user_agent, args.tessdata, args.dpi)
    else:
        accept(args.only)


if __name__ == '__main__':
    main()
