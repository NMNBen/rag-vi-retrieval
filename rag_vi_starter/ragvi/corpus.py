"""Đọc/ghi corpus và bộ đánh giá."""
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data' / 'processed'
EVAL = ROOT / 'data' / 'eval'
INDEXES = ROOT / 'indexes'

DOMAINS = ('education', 'it', 'general', 'law')
# Dạng câu hỏi dùng để phân tích theo nhóm (và để kiểm chứng Adaptive Hybrid).
QUERY_TYPES = {
    'verbatim': 'Gần nguyên văn (nhiều từ trùng với tài liệu)',
    'paraphrase': 'Diễn đạt lại (ít từ trùng, cùng ý)',
    'terminology': 'Thuật ngữ / viết tắt / tiếng Anh chuyên ngành',
    'reference': 'Tham chiếu cụ thể (số hiệu, Điều, tên riêng, mã)',
    'keyword': 'Truy vấn ngắn kiểu từ khóa',
    'no_diacritics': 'Viết không dấu',
}


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl_atomic(path, items):
    """Ghi ra tệp tạm rồi thay thế, tránh hỏng tệp nếu bị ngắt giữa chừng."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix='.tmp')
    with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
        for obj in items:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def load_manifest():
    return json.loads((PROCESSED / 'manifest.json').read_text(encoding='utf-8'))


def load_passages():
    return read_jsonl(PROCESSED / 'passages.jsonl')


def index_text(p, with_title=True, with_section=True):
    """Văn bản đưa vào chỉ mục: tiêu đề + section (nếu có) + nội dung.

    Áp dụng như nhau cho mọi phương pháp; passage['text'] và qrels không phụ thuộc lựa chọn này.
    """
    parts = []
    if with_title and p.get('title'):
        parts.append(p['title'])
    if with_section and p.get('section'):
        parts.append(p['section'])
    parts.append(p['text'])
    return '\n'.join(parts)
