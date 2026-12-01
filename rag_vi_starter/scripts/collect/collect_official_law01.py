"""Collect a 10-document law pilot from the Vietnamese Government document portal.

Install in rag_vi_starter/scripts/collect/collect_official_law01.py.
Dependencies: requests, beautifulsoup4, pymupdf (or fitz) already in starter.

This collects ORIGINAL legal documents, NOT a current consolidated legal position.
Never infer that a document is still in force from its effective date alone.
Does not overwrite source JSON. One PDF expected per curated document;
scans/multiple attachments are flagged for review rather than silently imported.
"""
import argparse
import hashlib
import sys
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit

import requests
from bs4 import BeautifulSoup
try:
    import pymupdf as fitz
except ImportError:
    import fitz

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data' / 'raw' / 'law'
SNAP = ROOT / 'source_snapshots' / 'official_law01'
PREFIX = 'LAW_GOV_BASE_'
BASE = 'https://vanban.chinhphu.vn/'
ALLOWED_HOSTS = {'vanban.chinhphu.vn', 'datafiles.chinhphu.vn'}
# Official Government portal doc IDs and document numbers, checked 2026-11-23.
# Issued/amended documents are retained as historical snapshots; NEVER label them
# as current effective law until independently checked in the MOJ national DB.
# (số hiệu, docid trên cổng, tên ngắn, đợt thu thập)
DOCUMENTS = [
    ('64/2025/QH15', 213327, 'Luật Ban hành văn bản quy phạm pháp luật', 'LAW-01'),
    ('87/2025/QH15', 214592, 'Luật sửa đổi Luật Ban hành văn bản quy phạm pháp luật', 'LAW-01'),
    ('91/2025/QH15', 214590, 'Luật Bảo vệ dữ liệu cá nhân', 'LAW-01'),
    ('74/2025/QH15', 214560, 'Luật Việc làm', 'LAW-01'),
    ('26/2023/QH15', 209628, 'Luật Căn cước', 'LAW-01'),
    ('73/2025/QH15', 214559, 'Luật Nhà giáo', 'LAW-01'),
    ('76/2025/QH15', 214562, 'Luật sửa đổi Luật Doanh nghiệp', 'LAW-01'),
    ('356/2025/NĐ-CP', 216387, 'Nghị định hướng dẫn Luật Bảo vệ dữ liệu cá nhân', 'LAW-01'),
    ('168/2024/NĐ-CP', 212167, 'Nghị định xử phạt giao thông đường bộ', 'LAW-01'),
    ('194/2025/NĐ-CP', 214448, 'Nghị định về dữ liệu mở và chia sẻ dữ liệu', 'LAW-01'),
    # LAW-02 (2026-11-25): luật gốc 2018-2024 (bản 2025 trên cổng phần lớn là PDF scan).
    # docid lấy từ danh mục https://vanban.chinhphu.vn/he-thong-van-ban?classid=1&mode=1&typegroupid=3
    # Chọn để giao thoa chủ đề với education/it/general (tạo ca nhiễu liên lĩnh vực) và đời sống công dân.
    ('43/2019/QH14', 197310, 'Luật Giáo dục', 'LAW-02'),
    ('46/2019/QH14', 198547, 'Luật Thư viện', 'LAW-02'),
    ('24/2018/QH14', 206114, 'Luật An ninh mạng', 'LAW-02'),
    ('20/2023/QH15', 208421, 'Luật Giao dịch điện tử', 'LAW-02'),
    ('60/2024/QH15', 212488, 'Luật Dữ liệu', 'LAW-02'),
    ('24/2023/QH15', 209631, 'Luật Viễn thông', 'LAW-02'),
    ('45/2024/QH15', 212473, 'Luật Di sản văn hóa', 'LAW-02'),
    ('28/2023/QH15', 209626, 'Luật Tài nguyên nước', 'LAW-02'),
    ('68/2020/QH14', 202609, 'Luật Cư trú', 'LAW-02'),
    ('49/2019/QH14', 198548, 'Luật Xuất cảnh, nhập cảnh của công dân Việt Nam', 'LAW-02'),
    ('57/2020/QH14', 200445, 'Luật Thanh niên', 'LAW-02'),
    ('19/2023/QH15', 208363, 'Luật Bảo vệ quyền lợi người tiêu dùng', 'LAW-02'),
    ('44/2019/QH14', 197311, 'Luật Phòng, chống tác hại của rượu, bia', 'LAW-02'),
    ('73/2021/QH14', 204940, 'Luật Phòng, chống ma túy', 'LAW-02'),
    ('13/2022/QH15', 207711, 'Luật Phòng, chống bạo lực gia đình', 'LAW-02'),
    ('36/2024/QH15', 211194, 'Luật Trật tự, an toàn giao thông đường bộ', 'LAW-02'),
    ('33/2024/QH15', 211191, 'Luật Lưu trữ', 'LAW-02'),
    ('05/2022/QH15', 206169, 'Luật Điện ảnh', 'LAW-02'),
]
STOP_HTTP = {401, 403, 429, 503}


def doc_id(number):
    return PREFIX + hashlib.sha1(number.encode('utf-8')).hexdigest()[:12].upper()


def normalize(text):
    text = unicodedata.normalize('NFC', text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[\u200b-\u200d\ufeff]', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def date_iso(s):
    if not s:
        return None
    match = re.search(r'\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b', s)
    if not match:
        raise ValueError('Unrecognized date format: ' + repr(s))
    from datetime import date
    return date(int(match[3]), int(match[2]), int(match[1])).isoformat()


def extract_page_metadata(html, expected_number):
    soup = BeautifulSoup(html, 'html.parser')
    for element in soup(['script', 'style', 'noscript']):
        element.decompose()
    strings = [re.sub(r'\s+', ' ', x).strip() for x in soup.stripped_strings]
    def field(label, required=True):
        for i, value in enumerate(strings):
            if value == label and i + 1 < len(strings):
                return strings[i + 1]
            if value.startswith(label + ' '):
                return value[len(label):].strip()
        if required:
            raise ValueError('Missing official page metadata field ' + label)
        return None
    number = field('Số ký hiệu')
    if re.sub(r'\s+', '', number).casefold() != re.sub(r'\s+', '', expected_number).casefold():
        raise ValueError(f'Wrong document number: expected {expected_number!r}, got {number!r}')
    result = {
        'document_number': number,
        'issued_date': date_iso(field('Ngày ban hành')),
        'effective_date_published': date_iso(field('Ngày có hiệu lực', False)),
        'document_type': field('Loại văn bản'),
        'issuing_authority': field('Cơ quan ban hành'),
        'summary': field('Trích yếu'),
    }
    # Details pages have one or more official PDF attachment anchors.
    attachments = []
    for a in soup.find_all('a', href=True):
        url = urljoin(BASE, a['href'])
        u = urlsplit(url)
        if u.scheme != 'https' or u.hostname not in ALLOWED_HOSTS:
            continue
        if re.search(r'\.pdf(?:$|[?#])', url, flags=re.I):
            if url not in attachments:
                attachments.append(url)
    if not attachments:
        raise ValueError('No official PDF attachment found; cannot use page summary as full text')
    if len(attachments) != 1:
        raise ValueError('Multiple PDF attachments (' + str(len(attachments)) +
                         '); may contain parts/appendices. Review and merge manually: ' +
                         ', '.join(attachments[:6]))
    result['pdf_url'] = attachments[0]
    return result


def extract_pdf(pdf_bytes):
    if not pdf_bytes.startswith(b'%PDF-'):
        raise ValueError('Attachment is not a PDF')
    if len(pdf_bytes) > 35 * 1024 * 1024:
        raise ValueError('PDF unexpectedly large; review manually')
    try:
        with fitz.open(stream=pdf_bytes, filetype='pdf') as pdf:
            if pdf.is_encrypted or pdf.page_count < 1 or pdf.page_count > 400:
                raise ValueError('Encrypted, empty, or unreasonably long PDF')
            texts = [page.get_text('text', sort=True) for page in pdf]
            pages = pdf.page_count
    except Exception as exc:
        raise ValueError('Unable to parse PDF: ' + str(exc)) from exc
    content = normalize('\n\n'.join(texts))
    if len(content.split()) < 150 or len(content) < 1200:
        raise ValueError('PDF has insufficient extractable text; possible scan; OCR/manual review needed')
    if content.count('\ufffd') > 3:
        raise ValueError('Invalid Unicode characters in PDF extraction')
    # A legal document must have minimally structured articles (do not OCR blindly).
    if not re.search(r'\bĐiều\s+\d+', content, re.IGNORECASE):
        raise ValueError('Article headings not found in PDF text; review extraction/order')
    return content, pages


def ensure_url(url):
    parts = urlsplit(url)
    if parts.scheme != 'https' or parts.hostname not in ALLOWED_HOSTS:
        raise ValueError('Unexpected URL/redirect host: ' + url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved', action='store_true', help='Confirm source conditions/attribution reviewed')
    parser.add_argument('--user-agent', required=True, help='Descriptive project UA with contact address')
    parser.add_argument('--only', choices=[x[0] for x in DOCUMENTS], metavar='NUMBER')
    parser.add_argument('--batch', choices=sorted({x[3] for x in DOCUMENTS}), help='Chỉ thu thập một đợt, vd. LAW-02')
    parser.add_argument('--list', action='store_true', help='List 10 official portal records without requesting')
    args = parser.parse_args()
    if args.list:
        for number, portal_id, title, batch in DOCUMENTS:
            print(f'{batch} | {number} | {title} | {BASE}?{urlencode({"docid":portal_id,"pageid":27160})}')
        return
    if not args.approved:
        parser.error('Review source terms and provide --approved')
    if len(args.user_agent) < 15:
        parser.error('Provide descriptive User-Agent')
    if '@' not in args.user_agent and 'https://' not in args.user_agent:
        print('NOTE: User-Agent không có thông tin liên hệ; nên thêm khi thu thập số lượng lớn.')
    RAW.mkdir(parents=True, exist_ok=True)
    SNAP.mkdir(parents=True, exist_ok=True)
    choices = [r for r in DOCUMENTS if (args.only is None or r[0] == args.only) and (args.batch is None or r[3] == args.batch)]
    with requests.Session() as session:
        session.headers.update({'User-Agent': args.user_agent, 'Accept': 'text/html,application/pdf;q=0.9,*/*;q=0.7'})
        last_call = 0.0
        def request(url, size_limit, redirect_count=0):
            nonlocal last_call
            if redirect_count > 5:
                raise ValueError('Too many HTTP redirects')
            ensure_url(url)
            time.sleep(max(0, 1.5 - (time.monotonic() - last_call)))
            # No cross-site redirects or retries on authorization/rate limits.
            try:
                with session.get(url, timeout=45, allow_redirects=False, stream=True) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        redirect = urljoin(url, response.headers.get('Location', ''))
                        ensure_url(redirect)
                        last_call = time.monotonic()
                        return request(redirect, size_limit, redirect_count + 1)
                    if response.status_code in STOP_HTTP:
                        raise RuntimeError('HTTP ' + str(response.status_code) + ': stop requests, review access/rate limits')
                    response.raise_for_status()
                    data = bytearray()
                    for chunk in response.iter_content(65536):
                        data.extend(chunk)
                        if len(data) > size_limit:
                            raise ValueError('Response size exceeds safe limit')
                    last_call = time.monotonic()
                    return bytes(data), response.headers.get('Content-Type', '')
            finally:
                last_call = time.monotonic()

        for number, portal_id, short_title, batch in choices:
            key = doc_id(number)
            path = RAW / f'{key}.json'
            if path.exists():
                try:
                    prev = json.loads(path.read_text(encoding='utf-8'))
                    if prev.get('doc_id') != key or prev.get('document_number') != number or prev.get('domain') != 'law':
                        raise ValueError('Existing JSON has conflicting metadata')
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    print('STOP: conflicting existing file:', path, exc)
                    break
                print('SKIP existing:', number)
                continue
            url = BASE + '?' + urlencode({'docid': portal_id, 'pageid': 27160})
            try:
                html_bytes, content_type = request(url, 3 * 1024 * 1024)
                if 'html' not in content_type.lower() and not html_bytes.lstrip().startswith(b'<!'):
                    raise ValueError('Official detail page is not HTML')
                metadata = extract_page_metadata(html_bytes, number)
                pdf_bytes, _ = request(metadata['pdf_url'], 35 * 1024 * 1024)
                content, page_count = extract_pdf(pdf_bytes)
                if len(content.split()) > 100000:
                    raise ValueError('Unusually long extract; review first')
                file_html = SNAP / f'{key}_{portal_id}.html'
                file_pdf = SNAP / f'{key}_{portal_id}.pdf'
                if file_html.exists() and file_html.read_bytes() != html_bytes:
                    raise ValueError('Existing HTML snapshot differs: manual review required')
                if file_pdf.exists() and file_pdf.read_bytes() != pdf_bytes:
                    raise ValueError('Existing PDF snapshot differs: manual review required')
                if not file_html.exists():
                    file_html.write_bytes(html_bytes)
                if not file_pdf.exists():
                    file_pdf.write_bytes(pdf_bytes)
                doc = {
                    'doc_id': key, 'domain': 'law',
                    'title': metadata['summary'] or short_title,
                    'text': content, 'source_url': url,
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
                    'snapshot_html_sha256': hashlib.sha256(html_bytes).hexdigest(),
                    'snapshot_pdf_sha256': hashlib.sha256(pdf_bytes).hexdigest(),
                    'snapshot_text_sha256': hashlib.sha256(content.encode('utf-8')).hexdigest(),
                    'pdf_pages': page_count,
                    'collection_batch': batch,
                    'rights_note': 'Official text only. Verify amendment/repeal/expiry in national law database before time-sensitive answers; preserve attribution.',
                }
                with path.open('x', encoding='utf-8') as handle:
                    json.dump(doc, handle, ensure_ascii=False, indent=2)
                print(f'OK: {number} | {len(content.split())} words | {page_count} PDF pages | {path.name}')
                print('REVIEW LEGAL STATUS: publication/effective date is not current validity')
            except RuntimeError as exc:
                print('STOP:', number, '|', exc)
                break
            except (requests.RequestException, ValueError, OSError) as exc:
                print('REVIEW:', number, '|', exc)
        total = sum((RAW / f'{doc_id(n)}.json').is_file() for n, _, _, _ in DOCUMENTS)
        all_total = len(list(RAW.glob('*.json')))
        print('Curated total:', total, '/', len(DOCUMENTS))
        print('Law total:', all_total)
        print('Legal status still needs independent checking for each document.')

if __name__ == '__main__':
    main()
