"""Đọc raw đã kiểm tra nguồn, chuẩn hóa, chia passage cho mọi baseline.

Chiến lược chia đoạn (v3):
- Tài liệu thường: gom các đoạn văn (ngăn bởi dòng trống) thành passage <= chunk_words từ,
  không cắt ngang đoạn văn trừ khi đoạn văn dài hơn chunk_words (khi đó dùng cửa sổ trượt).
  Passage mới lấy lại tối đa overlap_words từ cuối passage trước để giữ ngữ cảnh.
- Văn bản luật: bỏ header Công báo/chữ ký số, nối dòng bị ngắt do PDF, rồi chia theo Điều.
  Một passage không bao giờ chứa hai Điều; Điều dài được chia nhỏ, trường `section` ghi Chương/Điều.
- Bất biến: passage['text'] == ' '.join(doc['text'].split()[word_start:word_start + word_count]).

Tiêu đề và `section` KHÔNG ghép vào `text` của passage. Nếu muốn ghép (thường có lợi cho dense
retrieval), hãy làm ở bước xây chỉ mục, để passage_id/qrels không phụ thuộc lựa chọn đó.
Sau khi gán nhãn qrels, KHÔNG đổi tham số chia đoạn nếu không gán nhãn lại.
"""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pymupdf as fitz

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
DOMAINS = {'education', 'it', 'law', 'general'}
LAW_FIELDS = ('document_number', 'issued_date', 'effective_date_published', 'document_type', 'issuing_authority',
              'legal_status', 'amendment_status', 'legal_as_of_date', 'source_pdf_url')
CHUNKER_VERSION = 'paragraph-pack-v1+law-article-v1'

# Lọc đoạn văn ngoại ngữ (vd. danh sách tên trường các nước, thư mục sách tiếng Anh).
# Không áp dụng cho IT vì đoạn code/SQL hợp lệ cũng ít dấu tiếng Việt.
VI_CHARS = re.compile(r'[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]', re.I)
FOREIGN_MIN_WORDS = 25
FOREIGN_MAX_VI_RATIO = 0.10
NO_LANG_FILTER = {'it'}

# Nhiễu đặc thù PDF Công báo.
LAW_NOISE_LINE = re.compile(r'^\s*(?:\d+\s+)?CÔNG BÁO/Số\b.*$|^\s*(?:Người ký|Email|Cơ quan|Thời gian ký)\s*:.*$')
LAW_CHAPTER = re.compile(r'^(Chương|Mục)\s+([IVXLC]+|\d+)\b\.?\s*(.*)$')
LAW_ARTICLE = re.compile(r'^Điều\s+\d+[a-zđ]?\.')
LAW_CLOSING = re.compile(r'^Luật này (?:đã )?được Quốc hội\b')


def normalize(text):
    text = unicodedata.normalize('NFC', text)
    text = re.sub(r'[​‌‍﻿]', '', text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def vi_ratio(words):
    return sum(1 for w in words if VI_CHARS.search(w)) / max(1, len(words))


# ---------------------------------------------------------------- đọc raw
def get_raw_records():
    for path in sorted(RAW.rglob('*')):
        if not path.is_file() or path.name.endswith('.meta.json'):
            continue
        if path.suffix.lower() not in {'.json', '.txt', '.md', '.pdf'}:
            continue
        domain = path.relative_to(RAW).parts[0]
        if domain not in DOMAINS:
            continue
        if path.suffix.lower() == '.json':
            obj = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(obj, dict) or 'text' not in obj:
                continue
            meta, raw_text = obj, obj['text']
        else:
            meta_path = path.with_suffix('.meta.json')
            if not meta_path.exists():
                print(f'SKIP (thiếu metadata): {path}. Cần tạo {meta_path.name}')
                continue
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            if path.suffix.lower() == '.pdf':
                with fitz.open(path) as pdf:
                    raw_text = '\n\n'.join(page.get_text('text', sort=True) for page in pdf)
            else:
                raw_text = path.read_text(encoding='utf-8')
        if meta.get('approved_for_research') is False or (path.suffix.lower() != '.json' and meta.get('approved_for_research') is not True):
            print(f'SKIP (chưa duyệt quyền sử dụng): {path}')
            continue
        if not meta.get('source_url') or not meta.get('title') or not meta.get('license'):
            print(f'SKIP (thiếu title, source_url hoặc license): {path}')
            continue
        yield path, domain, meta, normalize(raw_text)


# ---------------------------------------------------------------- cấu trúc văn bản
def generic_structure(text, domain, stats, max_doc_words=0):
    """Trả về (danh sách dòng của text sạch, danh sách section). Mỗi section: (nhãn, [chỉ số dòng]).

    max_doc_words > 0: chỉ giữ phần đầu tài liệu, dừng tại ranh giới đoạn văn đầu tiên
    khi đã đạt ngưỡng (đoạn văn vượt ngưỡng vẫn được giữ trọn).
    """
    paragraphs, kept_words = [], 0
    for block in re.split(r'\n\s*\n', text):
        if max_doc_words and kept_words >= max_doc_words:
            stats['words_truncated'] += len(block.split())
            continue
        para = ' '.join(block.split())
        if not para:
            continue
        words = para.split()
        if (domain not in NO_LANG_FILTER and len(words) >= FOREIGN_MIN_WORDS
                and vi_ratio(words) < FOREIGN_MAX_VI_RATIO):
            stats['foreign_paragraphs_dropped'] += 1
            stats['foreign_words_dropped'] += len(words)
            continue
        paragraphs.append(para)
        kept_words += len(words)
    return paragraphs, '\n\n', [(None, list(range(len(paragraphs))))]


def law_structure(text, stats):
    """Làm sạch PDF Công báo, nối dòng bị ngắt, chia section theo Điều."""
    lines = []
    for raw_line in text.split('\n'):
        if not raw_line.strip():
            continue
        if LAW_NOISE_LINE.match(raw_line):
            stats['law_noise_lines_dropped'] += 1
            continue
        line = ' '.join(raw_line.split())
        starts_new = raw_line[:1].isspace() or not lines or LAW_ARTICLE.match(line) or LAW_CHAPTER.match(line)
        if starts_new:
            lines.append(line)
        else:  # dòng bị ngắt do khổ giấy PDF -> nối vào dòng trước
            lines[-1] += ' ' + line
            stats['law_lines_joined'] += 1

    sections, current_label, current = [], 'Phần mở đầu', []
    heading = {'Chương': None, 'Mục': None}
    open_heading = None  # Chương/Mục vừa gặp, đang chờ (các) dòng tên viết hoa
    for i, line in enumerate(lines):
        m_ch = LAW_CHAPTER.match(line)
        if m_ch:
            if current:
                sections.append((current_label, current))
            current = []
            kind = m_ch.group(1)
            heading[kind] = f'{kind} {m_ch.group(2)}' + (f'. {m_ch.group(3)}' if m_ch.group(3) else '')
            if kind == 'Chương':
                heading['Mục'] = None
            open_heading = kind
            current_label = None  # dòng tiêu đề Chương/Mục không thuộc passage nào
            continue
        if open_heading and line.isupper():  # tên Chương/Mục, có thể kéo dài nhiều dòng
            sep = '. ' if heading[open_heading].count('.') == 0 else ' '
            heading[open_heading] += sep + line
            continue
        open_heading = None
        chapter = ' > '.join(h for h in (heading['Chương'], heading['Mục']) if h)
        if LAW_ARTICLE.match(line) or LAW_CLOSING.match(line):
            if current:
                sections.append((current_label, current))
            if LAW_ARTICLE.match(line):
                title = line if len(line) <= 160 else line[:160].rsplit(' ', 1)[0] + ' …'
                label = f'{chapter} | {title}' if chapter else title
            else:
                label = 'Phần kết'
            current_label, current = label, [i]
            continue
        if current_label is None:  # nội dung lạ ngay sau tiêu đề Chương -> giữ, gắn nhãn Chương
            current_label = chapter
        current.append(i)
    if current:
        sections.append((current_label, current))
    stats['law_articles'] += sum(1 for label, _ in sections if label and 'Điều ' in label)
    return lines, '\n', sections


# ---------------------------------------------------------------- chia passage
def pack(units, size, overlap, min_new):
    """units: các khoảng [s, e) liền kề trong danh sách từ của tài liệu. Trả về các khoảng passage."""
    chunks, cs, ce, new_start = [], None, None, None

    def flush():
        nonlocal cs, ce, new_start
        if cs is None:
            return
        n_new = ce - new_start
        if n_new < min_new and chunks and chunks[-1][1] == new_start and ce - chunks[-1][0] <= size + min_new:
            chunks[-1] = (chunks[-1][0], ce)  # phần đuôi quá ngắn -> nhập vào passage trước
        else:
            chunks.append((cs, ce))
        cs = ce = new_start = None

    for s, e in units:
        n = e - s
        if n > size:  # đoạn văn quá dài -> cửa sổ trượt, cửa sổ cuối căn phải để luôn đủ size từ
            if cs is not None and ce - new_start < min_new and ce == s:
                s, cs = cs, None  # phần đang chờ quá ngắn -> gộp vào cửa sổ trượt thay vì đứng riêng
            else:
                flush()
            starts = list(range(s, e - size, size - overlap)) + [e - size]
            chunks.extend((x, x + size) for x in starts)
            continue
        if cs is not None and ce - cs + n > size:
            flush()
        if cs is None:
            k = 0
            if chunks and chunks[-1][1] == s:
                k = max(0, min(overlap, size - n, chunks[-1][1] - chunks[-1][0]))
            cs, ce, new_start = s - k, e, s
        else:
            ce = e
    flush()
    return chunks


def build_document(path, domain, meta, text, stats, max_doc_words=0):
    if domain == 'law':  # không cắt văn bản luật: mất Điều cuối là mất nội dung pháp lý
        lines, sep, sections = law_structure(text, stats)
        truncated_from = None
    else:
        before = stats['words_truncated']
        lines, sep, sections = generic_structure(text, domain, stats, max_doc_words)
        cut = stats['words_truncated'] - before
        truncated_from = sum(len(x.split()) for x in lines) + cut if cut else None
        stats['documents_truncated'] += bool(cut)
    clean = sep.join(lines)
    if len(clean) < 400:
        print(f'SKIP (<400 ký tự, có thể là PDF scan hoặc dữ liệu lỗi): {path}')
        return None
    offsets, pos = [], 0
    for line in lines:
        n = len(line.split())
        offsets.append((pos, pos + n))
        pos += n
    doc_id = meta.get('doc_id') or 'DOC_' + hashlib.sha1(meta['source_url'].encode()).hexdigest()[:12].upper()
    doc = {
        'doc_id': doc_id, 'domain': domain,
        'title': meta['title'], 'text': clean,
        'source_url': meta['source_url'], 'license': meta['license'],
        'publisher': meta.get('publisher', ''),
        'downloaded_at': meta.get('downloaded_at', datetime.now(timezone.utc).isoformat()),
        'source_revision': meta.get('source_revision'),
        'history_url': meta.get('history_url', ''),
        'license_url': meta.get('license_url', ''),
        'source_filename': path.relative_to(ROOT).as_posix(),
        'machine_translated': bool(meta.get('machine_translated', False)),
        'truncated_from_words': truncated_from,  # None = giữ nguyên; số = độ dài (từ) trước khi cắt
        'sha256_text': hashlib.sha256(clean.encode('utf-8')).hexdigest(),
        **({key: meta.get(key) for key in LAW_FIELDS} if domain == 'law' else {})
    }
    return doc, offsets, sections


def make_passages(doc, offsets, sections, size, overlap, min_new):
    words = doc['text'].split()
    passages = []
    for label, line_ids in sections:
        units = [offsets[i] for i in line_ids if offsets[i][1] > offsets[i][0]]
        for s, e in pack(units, size, overlap, min_new):
            passages.append({
                'passage_id': f"{doc['doc_id']}_P{len(passages) + 1:04d}",
                'doc_id': doc['doc_id'],
                'domain': doc['domain'],
                'title': doc['title'],
                'section': label,
                'source_url': doc['source_url'],
                'passage_index': len(passages) + 1,
                'word_start': s,
                'word_count': e - s,
                'machine_translated': doc['machine_translated'],
                'text': ' '.join(words[s:e]),
                **({key: doc.get(key) for key in LAW_FIELDS} if doc['domain'] == 'law' else {})
            })
    return passages


def write_jsonl(path, items):
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for obj in items:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus-version', required=True, help='VD: multidomain-v3. Đổi tên mỗi lần dữ liệu thay đổi.')
    parser.add_argument('--chunk-words', type=int, default=180)
    parser.add_argument('--overlap-words', type=int, default=40)
    parser.add_argument('--min-new-words', type=int, default=30,
                        help='Phần đuôi ít hơn số từ mới này sẽ được nhập vào passage trước')
    parser.add_argument('--max-doc-words', type=int, default=4000,
                        help='Giữ tối đa ~N từ đầu mỗi tài liệu (trừ luật) để cân bằng lĩnh vực; 0 = không cắt')
    args = parser.parse_args()
    if not 0 <= args.overlap_words < args.chunk_words:
        parser.error('overlap-words phải nhỏ hơn chunk-words')
    PROCESSED.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    seen_hashes, seen_ids, documents, passages = set(), set(), [], []
    for path, domain, meta, text in get_raw_records():
        built = build_document(path, domain, meta, text, stats, args.max_doc_words)
        if built is None:
            continue
        doc, offsets, sections = built
        if doc['sha256_text'] in seen_hashes or doc['doc_id'] in seen_ids:
            print(f'SKIP trùng nội dung/ID: {doc["title"]}')
            continue
        seen_hashes.add(doc['sha256_text'])
        seen_ids.add(doc['doc_id'])
        documents.append(doc)
        passages.extend(make_passages(doc, offsets, sections, args.chunk_words, args.overlap_words, args.min_new_words))
    write_jsonl(PROCESSED / 'documents.jsonl', documents)
    write_jsonl(PROCESSED / 'passages.jsonl', passages)
    manifest = {
        'corpus_version': args.corpus_version,
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'chunker': CHUNKER_VERSION,
        'chunk_words': args.chunk_words, 'overlap_words': args.overlap_words, 'min_new_words': args.min_new_words,
        'max_doc_words': args.max_doc_words, 'max_doc_words_applies_to': ['education', 'general', 'it'],
        'foreign_filter': {'min_words': FOREIGN_MIN_WORDS, 'max_vi_ratio': FOREIGN_MAX_VI_RATIO,
                           'exempt_domains': sorted(NO_LANG_FILTER)},
        'document_count': len(documents), 'passage_count': len(passages),
        'documents_per_domain': dict(Counter(d['domain'] for d in documents)),
        'passages_per_domain': dict(Counter(p['domain'] for p in passages)),
        'machine_translated_documents': sum(d['machine_translated'] for d in documents),
        'cleaning_stats': dict(stats),
        'passages_sha256': hashlib.sha256((PROCESSED / 'passages.jsonl').read_bytes()).hexdigest(),
        'warning': 'KHÔNG thay đổi cách chunking sau khi gán nhãn qrels nếu không tái gán nhãn.'
    }
    (PROCESSED / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Đã tạo: {len(documents)} documents, {len(passages)} passages. Manifest: {args.corpus_version}')
    print('Passages/domain:', manifest['passages_per_domain'])
    print('Làm sạch:', dict(stats))


if __name__ == '__main__':
    main()
