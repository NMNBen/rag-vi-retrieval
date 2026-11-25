"""Mo rong CNTT: 12 trang Google Machine Learning Crash Course tieng Viet.
Chi thu thap phan van ban; khong thu thap khoi ma, hinh anh hay video.
"""
import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from tag_machine_translation import detect_html  # cờ machineTranslated của trang

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://developers.google.com'

SLUGS = [
    'linear-regression',
    'linear-regression/loss',
    'linear-regression/gradient-descent',
    'logistic-regression',
    'classification/accuracy-precision-recall',
    'numerical-data/normalization',
    'categorical-data/one-hot-encoding',
    'overfitting/dividing-datasets',
    'neural-networks',
    'embeddings',
    'embeddings/obtaining-embeddings',
    'llm',

    # Bo sung bai giang chi tiet
    'logistic-regression/sigmoid-function',
    'neural-networks/multi-class',
]


UI = re.compile(r'Sử\s+dụng\s+bộ\s+sưu\s+tập\s+để\s+sắp\s+xếp\s+ngăn\s+nắp\s+các\s+trang\s+Lưu\s+và\s+phân\s+loại\s+nội\s+dung\s+dựa\s+trên\s+lựa\s+chọn\s+ưu\s+tiên\s+của\s+bạn\.?', re.I)

def extract(html):
    soup = BeautifulSoup(html, 'html.parser')
    lang = (soup.html.get('lang', '') if soup.html else '').lower()
    if not lang.startswith('vi'):
        raise ValueError(f'Ngon ngu HTML khong phai tieng Viet: {lang!r}')
    body = soup.select_one('.devsite-article-body')
    if body is None:
        raise ValueError('Khong tim thay vung noi dung bai viet')
    title = soup.select_one('h1.devsite-page-title') or soup.select_one('h1')
    if title is None:
        raise ValueError('Thieu tieu de')
    # Kiem tra lien ket giay phep tren trang; khong gan nhan khi chua thay.
    if not soup.select_one('a[href*="creativecommons.org/licenses/by/4.0"]'):
        raise ValueError('Khong thay lien ket CC BY 4.0; can kiem tra thu cong')
    for node in body.select('pre, script, style, nav, footer, table, figure, aside, devsite-code, devsite-feedback, devsite-bookmark, devsite-quiz, iframe, video, audio, button, .devsite-article-footer'):
        if node.parent is not None:
            node.decompose()
    lines = []
    for node in body.select('h2, h3, h4, h5, p, li'):
        if node.find_parent('li'):
            continue
        text = ' '.join(node.get_text(' ', strip=True).split())
        if text:
            lines.append(text)
    text = UI.sub('', '\n\n'.join(lines)).strip()
    if len(text) < 400:
        raise ValueError('Noi dung qua ngan')
    clean_title = ' '.join(UI.sub('', title.get_text(' ', strip=True)).split())
    if not clean_title:
        raise ValueError('Tieu de rong sau khi lam sach')
    return clean_title, text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--user-agent', required=True)
    parser.add_argument('--approved', action='store_true', help='Xac nhan da doc dieu kien su dung va kiem tra nguon')
    args = parser.parse_args()
    if not args.approved:
        parser.error('Can doc dieu kien su dung va xac nhan --approved truoc khi thu thap')
    out = ROOT / 'data' / 'raw' / 'it'
    snapshots = ROOT / 'source_snapshots' / 'google_ml'
    out.mkdir(parents=True, exist_ok=True)
    snapshots.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers.update({'User-Agent': args.user_agent, 'Accept-Language': 'vi'})
        r = session.get(BASE + '/robots.txt', timeout=30)
        if r.status_code != 200:
            raise SystemExit(f'Khong kiem tra duoc robots.txt (HTTP {r.status_code}); dung thu thap.')
        robots = RobotFileParser()
        robots.parse(r.text.splitlines())
        delay = max(2, robots.crawl_delay(args.user_agent) or 0)
        rate = robots.request_rate(args.user_agent)
        if rate and rate.requests:
            delay = max(delay, rate.seconds / rate.requests)
        for slug in SLUGS:
            url = f'{BASE}/machine-learning/crash-course/{slug}?hl=vi'
            if not robots.can_fetch(args.user_agent, url):
                print('SKIP robots.txt:', url)
                continue
            doc_id = 'IT_GOOGLE_ML_' + slug.upper().replace('-', '_').replace('/', '_')
            dest = out / f'{doc_id}.json'
            if dest.exists():
                print('SKIP da co:', doc_id)
                continue
            try:
                resp = session.get(url, timeout=30, allow_redirects=False)
                if resp.status_code in (403, 429, 503):
                    print('DUNG HTTP', resp.status_code, url)
                    break
                if resp.status_code != 200:
                    print('SKIP HTTP', resp.status_code, url)
                    continue
                html = resp.content.decode('utf-8')
                title, text = extract(html)
                moment = datetime.now(timezone.utc).isoformat()
                sha = hashlib.sha256(resp.content).hexdigest()
                record = {'doc_id': doc_id, 'domain': 'it', 'title': title, 'text': text,
                          'source_url': url, 'publisher': 'Google for Developers / Machine Learning Crash Course',
                          'license': 'CC BY 4.0 (page notice; exceptions may apply)',
                          'license_url': 'https://creativecommons.org/licenses/by/4.0/',
                          'downloaded_at': moment, 'source_revision': sha,
                          'approved_for_research': True,
                          'machine_translated': detect_html(html),
                          'rights_note': 'Text only; removed UI, standalone code blocks, tables, figures and media; verify exceptions and attribute source; source_revision is SHA-256 of HTML snapshot. Translation and formula fidelity need manual review.'}
                (snapshots / f'{doc_id}.html').write_bytes(resp.content)
                dest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f'OK: {title} -> {dest.name} ({len(text)} ky tu)')
            except (requests.RequestException, ValueError) as exc:
                print(f'SKIP {url}: {exc}')
            finally:
                time.sleep(delay)
    print('So file JSON ML hien co:', len(list(out.glob('IT_GOOGLE_ML_*.json'))))
    print('So file JSON IT hien co:', len(list(out.glob('*.json'))))


if __name__ == '__main__':
    main()
