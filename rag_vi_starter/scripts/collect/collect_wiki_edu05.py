"""Thu thap 10 bai Wikipedia tieng Viet ve giao duc dai hoc va cong nghe giao duc (EDU-05).

Dat tep nay tai scripts/collect/collect_wiki_edu05.py trong rag_vi_starter.
Phu thuoc: requests, beautifulsoup4, scripts/collect/collect_viwiki.py.
Khong ghi de cac JSON nguon da ton tai. Luu HTML goc va metadata nguon.
"""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup
from collect_viwiki import html_to_text

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data' / 'raw' / 'education'
SNAP = ROOT / 'source_snapshots' / 'wiki_edu05'
PREFIX = 'EDU_WIKI_HIGHER_'
TITLES = [
    'Giáo dục mở',
    'Phương pháp đào tạo theo hệ thống tín chỉ',
    'Học bổng',
    'Thạc sĩ',
    'Hệ quản trị đào tạo',
    'Khóa học trực tuyến đại chúng mở',
    'Moodle',
    'Google Classroom',
    'Phần mềm giáo dục',
    'Thư viện số',
]
# Tin hieu phai ra soat, KHONG tu dong xoa noi dung.
NOISE = re.compile(
    r'\b(?:ISBN|ISSN|(?-i:DOI)|Wayback Machine|Truy cập ngày|Lưu trữ bản gốc)\b',
    re.IGNORECASE,
)


def document_id(title):
    return PREFIX + hashlib.sha1(title.casefold().encode('utf-8')).hexdigest()[:12].upper()


def get_page(session, title):
    url = ('https://vi.wikipedia.org/w/rest.php/v1/page/'
           + quote(title.replace(' ', '_'), safe='') + '/with_html')
    for attempt in range(3):
        try:
            response = session.get(url, timeout=30)
        except requests.RequestException as exc:
            if attempt == 2:
                raise RuntimeError(f'Network error after retries: {title}: {exc}') from exc
            time.sleep(2 ** (attempt + 1))
            continue

        if response.status_code in (429, 503):
            retry_after = response.headers.get('Retry-After', '')
            if attempt == 2 or (retry_after and (not retry_after.isdigit() or int(retry_after) > 60)):
                raise RuntimeError(f'HTTP {response.status_code}: stop and retry later ({retry_after})')
            time.sleep(max(2, int(retry_after)) if retry_after.isdigit() else 2 ** (attempt + 1))
            continue
        if response.status_code == 404:
            raise ValueError('Article not found (HTTP 404); review the exact title')
        response.raise_for_status()
        return response.json()
    raise RuntimeError('Unable to fetch page')


def verify_article(session, canonical, revision):
    """Kiem tra trang dinh huong theo pageprops (khong chi CSS)."""
    time.sleep(1.5)
    response = session.get('https://vi.wikipedia.org/w/api.php', params={
        'action': 'query',
        'prop': 'info|pageprops',
        'ppprop': 'disambiguation',
        'titles': canonical,
        'format': 'json',
        'formatversion': 2,
    }, timeout=30)
    if response.status_code in (429, 503):
        raise RuntimeError(f'HTTP {response.status_code}: stop and retry later')
    response.raise_for_status()
    payload = response.json()
    pages = payload.get('query', {}).get('pages', [])
    if 'error' in payload or len(pages) != 1:
        raise ValueError('Cannot verify page properties')
    page = pages[0]
    if ('missing' in page or 'invalid' in page or page.get('ns') != 0
            or page.get('title') != canonical.replace('_', ' ')):
        raise ValueError('Page identity differs from requested article')
    if str(page.get('lastrevid')) != str(revision):
        raise ValueError('Revision changed during verification; rerun later')
    if 'disambiguation' in page.get('pageprops', {}):
        raise ValueError('Confirmed disambiguation page')
    print('VERIFIED article:', canonical, '| revision:', revision)


def prepare(payload, requested_title, session=None):
    html = payload.get('html') or ''
    canonical = payload.get('title') or requested_title
    revision = (payload.get('latest') or {}).get('id')
    license_info = payload.get('license') or {}
    license_url = license_info.get('url') or ''

    if not html or not revision:
        raise ValueError('Missing HTML or revision metadata')
    if 'creativecommons.org/licenses/by-sa/' not in license_url.lower():
        raise ValueError(f'Unexpected or missing license: {license_url!r}')
    if canonical.replace('_', ' ').casefold() != requested_title.casefold():
        raise ValueError(f'Canonical title differs: requested {requested_title!r}, got {canonical!r}')
    if session is not None:
        soup = BeautifulSoup(html, 'html.parser')
        if soup.select_one('.mw-disambig, .disambig, [typeof="mw:PageProp/disambiguation"]'):
            verify_article(session, canonical, revision)
    elif BeautifulSoup(html, 'html.parser').select_one(
            '.mw-disambig, .disambig, [typeof="mw:PageProp/disambiguation"]'):
        raise ValueError('Possible disambiguation page requires API verification')

    clean_text = html_to_text(html)
    if len(clean_text) < 400 or len(clean_text.split()) < 100:
        raise ValueError(f'Content too short: {len(clean_text.split())} words')
    if '\ufffd' in clean_text:
        raise ValueError('Replacement character found in extracted text')

    slug = quote(canonical.replace(' ', '_'), safe='')
    doc = {
        'doc_id': document_id(requested_title),
        'domain': 'education',
        'title': canonical.replace('_', ' '),
        'text': clean_text,
        'source_url': 'https://vi.wikipedia.org/wiki/' + slug,
        'history_url': 'https://vi.wikipedia.org/w/index.php?title=' + slug + '&action=history',
        'publisher': 'Wikipedia tiếng Việt (các tác giả đóng góp)',
        'license': license_info.get('title') or 'CC BY-SA (see license URL)',
        'license_url': license_url,
        'source_revision': revision,
        'downloaded_at': datetime.now(timezone.utc).isoformat(),
        'snapshot_sha256': hashlib.sha256(html.encode('utf-8')).hexdigest(),
        'approved_for_research': True,
        'collection_batch': 'EDU-05',
        'rights_note': (
            'Extracted and modified Wikipedia text; attribute contributors via page history, '
            'identify changes, and follow CC BY-SA and other applicable terms. '
            'Standalone code, tables and images may not survive text extraction.'
        ),
    }
    return doc, html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved', action='store_true',
                        help='Confirm you reviewed reuse terms and approve collection')
    parser.add_argument('--user-agent', required=True,
                        help='Descriptive project User-Agent with a contact email or URL')
    parser.add_argument('--only', choices=TITLES, metavar='TITLE',
                        help='Retry one specific article')
    args = parser.parse_args()
    if not args.approved:
        parser.error('Review source licenses and supply --approved')
    if len(args.user_agent) < 15 or ('@' not in args.user_agent and 'https://' not in args.user_agent):
        parser.error('Supply a descriptive User-Agent containing a contact address')

    OUT.mkdir(parents=True, exist_ok=True)
    SNAP.mkdir(parents=True, exist_ok=True)
    titles = [args.only] if args.only else TITLES
    with requests.Session() as session:
        session.headers.update({'User-Agent': args.user_agent, 'Accept': 'application/json'})
        for title in titles:
            doc_key = document_id(title)
            destination = OUT / (doc_key + '.json')
            if destination.exists():
                try:
                    previous = json.loads(destination.read_text(encoding='utf-8'))
                    if (previous.get('doc_id') != doc_key or previous.get('domain') != 'education'
                            or previous.get('title', '').casefold() != title.casefold()):
                        raise ValueError('Existing JSON has unexpected doc_id/domain')
                    if previous.get('collection_batch') != 'EDU-05':
                        raise ValueError('Existing JSON belongs to another collection batch')
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    print('STOP: existing file needs manual review:', destination, '|', exc)
                    break
                print('SKIP existing:', doc_key)
                continue
            try:
                payload = get_page(session, title)
                doc, html = prepare(payload, title, session)
                # A source snapshot is created once; unchanged snapshots are reusable.
                snapshot = SNAP / f'{doc_key}_{doc["source_revision"]}.html'
                if snapshot.exists():
                    if snapshot.read_bytes() != html.encode('utf-8'):
                        raise ValueError('Existing snapshot SHA mismatch; review manually')
                else:
                    with snapshot.open('xb') as handle:
                        handle.write(html.encode('utf-8'))
                with destination.open('x', encoding='utf-8') as handle:
                    json.dump(doc, handle, ensure_ascii=False, indent=2)
                print('OK:', doc['title'], '->', destination.name,
                      '|', len(doc['text'].split()), 'words')
                if len(doc['text'].split()) < 400:
                    print('REVIEW short article:', doc['title'], '|', len(doc['text'].split()),
                          'words; inspect relevance before finalizing corpus')
                hits = NOISE.findall(doc['text'])
                if hits:
                    print('REVIEW quality:', doc['title'], '| markers:', sorted(set(hits)),
                          '| inspect references before building the final corpus')
            except RuntimeError as exc:
                print('STOP:', exc)
                break
            except (requests.RequestException, ValueError, OSError) as exc:
                print('REVIEW:', title, '|', exc)
            finally:
                time.sleep(1.5)
    total = len(list(OUT.glob(PREFIX + '*.json')))
    print('EDU-05 total:', total, '/ 10')
    print('Education total:', len(list(OUT.glob('*.json'))))


if __name__ == '__main__':
    main()
