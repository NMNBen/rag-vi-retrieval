"""Thu thập bài viết Wikipedia tiếng Việt để tạo corpus thử nghiệm.
Chỉ chạy khi đã đọc điều kiện tái sử dụng Wikimedia và tự cung cấp User-Agent có liên hệ hợp lệ.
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

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data' / 'raw' / 'general'


def fetch_page(session, title):
    url = f"https://vi.wikipedia.org/w/rest.php/v1/page/{quote(title, safe='')}/with_html"
    for attempt in range(4):
        try:
            r = session.get(url, timeout=25)
            if r.status_code in (429, 503):
                delay = r.headers.get('Retry-After', '')
                sleep_for = min(int(delay), 30) if delay.isdigit() else 2 ** attempt
                print(f"Tạm dừng {sleep_for}s do HTTP {r.status_code}: {title}")
                time.sleep(sleep_for)
                continue
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"Lần {attempt + 1} lỗi: {title}: {exc}")
            time.sleep(2 ** attempt)
    return None



def html_to_text(html):
    soup = BeautifulSoup(html, 'html.parser')

    # 1. Loại bỏ các thành phần HTML không cần thiết
    for node in soup.select(
        'script, style, nav, footer, figure, table, '
        'sup.reference, .mw-editsection, .reflist, '
        '.mw-references-wrap, .references'
    ):
        node.decompose()

    # 2. Các mục cuối bài không dùng để truy xuất
    excluded_sections = {
    'chú thích',
    'tham khảo',
    'tài liệu tham khảo',
    'liên kết ngoài',
    'xem thêm',
    'đọc thêm',
    'ghi chú',
    'thư mục',
    'nguồn tham khảo',

    # Bo sung cac bien the tieu de
    'ghi chú và tham khảo',
    'ghi chú và chú thích',
    'chú thích và tham khảo',
    'ghi chú và tài liệu tham khảo',
    'chú thích và tài liệu tham khảo',
    'tham khảo và chú thích'
    'sách tham khảo',
}

    headings = {'h2', 'h3', 'h4', 'h5', 'h6'}
    lines = []

    # 3. Trích xuất nội dung theo thứ tự xuất hiện
    for node in soup.select('h2, h3, h4, h5, h6, p, li'):

        text = re.sub(
            r'\s+', ' ',
            node.get_text(' ', strip=True)
        ).strip()

        section = text.casefold().rstrip(':').strip()

        # Dừng khi đến mục tham khảo cuối bài
        if node.name == 'h2' and section in excluded_sections:
            break

        # Hạn chế việc trích xuất lặp danh sách lồng nhau
        if node.find_parent('li'):
            continue

        # Giữ lại tiêu đề kể cả khi ngắn
        if node.name in headings:
            if text:
                lines.append(text)

        # Giữ lại các đoạn văn có nội dung
        elif len(text) >= 35:
            lines.append(text)

    # 4. Ghép nội dung thành văn bản hoàn chỉnh
    return '\n\n'.join(lines)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--user-agent', required=True, help='VD: MyRAG/0.1 (email: you@example.org)')
    parser.add_argument('--titles', default=str(ROOT / 'config' / 'wiki_titles.txt'))
    args = parser.parse_args()
    if len(args.user_agent) < 15 or '@' not in args.user_agent and 'https://' not in args.user_agent:
        parser.error('Hãy sử dụng User-Agent rõ ràng, có email hoặc URL liên hệ hợp lệ.')
    OUT.mkdir(parents=True, exist_ok=True)
    titles = [x.strip() for x in Path(args.titles).read_text(encoding='utf-8').splitlines()
              if x.strip() and not x.strip().startswith('#')]
    session = requests.Session()
    session.headers.update({'User-Agent': args.user_agent, 'Accept': 'application/json'})
    for title in titles:
        payload = fetch_page(session, title)
        if not payload:
            continue
        text = html_to_text(payload.get('html', ''))
        if len(text) < 400:
            print(f'BỎ QUA nội dung quá ngắn: {title} ({len(text)} ký tự)')
            continue
        doc_id = 'GEN_WIKI_' + hashlib.sha1(title.casefold().encode('utf-8')).hexdigest()[:12].upper()
        obj = {
            'doc_id': doc_id,
            'domain': 'general',
            'title': payload.get('title', title),
            'text': text,
            'source_url': f"https://vi.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
            'history_url': f"https://vi.wikipedia.org/w/index.php?title={quote(title.replace(' ', '_'))}&action=history",
            'publisher': 'Wikipedia tiếng Việt (các tác giả đóng góp)',
            'license': payload.get('license', {}).get('title', 'Cần kiểm tra giấy phép'),
            'license_url': payload.get('license', {}).get('url'),
            'source_revision': payload.get('latest', {}).get('id'),
            'downloaded_at': datetime.now(timezone.utc).isoformat(),
            'rights_note': 'Ghi công, liên kết lịch sử tác giả và tuân thủ các điều kiện giấy phép tương ứng.'
        }
        dest = OUT / f'{doc_id}.json'
        dest.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'OK: {title} -> {dest.name} ({len(text)} ký tự)')
        time.sleep(1.2)


if __name__ == '__main__':
    main()
