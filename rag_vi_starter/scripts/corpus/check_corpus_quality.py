"""Kiểm tra corpus RAG: chỉ đọc, không thay đổi dữ liệu. Python 3, không cần cài thư viện."""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
NOISE = re.compile(
    r'\b(?:ISBN|ISSN|(?-i:DOI)|Wayback Machine|Truy cập ngày|Lưu trữ bản gốc)\b',
    re.I
)
HEADINGS = {
    'chú thích',
    'tham khảo',
    'tài liệu tham khảo',
    'liên kết ngoài',
    'xem thêm',
    'đọc thêm',
    'ghi chú',
    'thư mục',
    'nguồn tham khảo',
    'ghi chú và tham khảo',
    'ghi chú và chú thích',
    'chú thích và tham khảo',
    'ghi chú và tài liệu tham khảo',
    'chú thích và tài liệu tham khảo',
    'tham khảo và chú thích'
}

def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=ROOT/'data'/'processed')
    args = parser.parse_args()
    folder = args.folder
    docs = read_jsonl(folder/'documents.jsonl')
    passages = read_jsonl(folder/'passages.jsonl')
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))
    size, overlap = manifest['chunk_words'], manifest['overlap_words']
    if not 0 <= overlap < size:
        raise ValueError('Manifest: chunk size/overlap không hợp lệ')
    errors, warnings = [], []
    dmap = {d['doc_id']: d for d in docs}
    groups = defaultdict(list)
    if not docs or not passages:
        errors.append('Corpus rỗng')
    if len(dmap) != len(docs):
        errors.append('Trùng doc_id')
    if len({p['passage_id'] for p in passages}) != len(passages):
        errors.append('Trùng passage_id')
    if (len(docs), len(passages)) != (manifest['document_count'], manifest['passage_count']):
        errors.append('Số lượng không khớp manifest')
    words = {d['doc_id']: d['text'].split() for d in docs}
    for d in docs:
        did, t = d['doc_id'], d['text']
        if not t.strip() or not unicodedata.is_normalized('NFC', t) or '\ufffd' in t:
            errors.append(f'{did}: text rỗng/lỗi Unicode')
        if hashlib.sha256(t.encode('utf-8')).hexdigest() != d.get('sha256_text'):
            errors.append(f'{did}: SHA256 không khớp')
        for k in ('title','domain','source_url','license'):
            if not d.get(k):
                errors.append(f'{did}: thiếu {k}')
        # Văn bản QPPL không có giấy phép CC (không thuộc đối tượng bảo hộ quyền tác giả) -> không cần license_url.
        if (not d.get('license_url') and d['domain'] != 'law') or (did.startswith('GEN_WIKI_') and not d.get('source_revision')):
            warnings.append(f'{did}: cần rà soát giấy phép hoặc revision')
    max_words = size + manifest.get('min_new_words', 30)
    if manifest.get('passages_sha256') and manifest['passages_sha256'] != hashlib.sha256((folder/'passages.jsonl').read_bytes()).hexdigest():
        errors.append('passages.jsonl đã bị sửa sau khi build (SHA256 khác manifest) -> qrels có thể không còn hợp lệ')
    for p in passages:
        did, pid = p['doc_id'], p['passage_id']
        groups[did].append(p)
        if did not in dmap:
            errors.append(f'{pid}: không có document tương ứng')
            continue
        start, n, idx = p['word_start'], p['word_count'], p['passage_index']
        if pid != f'{did}_P{idx:04d}' or not 1 <= n <= max_words:
            errors.append(f'{pid}: sai chỉ số hoặc độ dài chunk ({n} từ)')
        if p['text'] != ' '.join(words[did][start:start+n]) or n != len(p['text'].split()):
            errors.append(f'{pid}: text/word_count không khớp tài liệu')
        if any(p.get(k) != dmap[did].get(k) for k in ('title','domain','source_url')):
            errors.append(f'{pid}: metadata không khớp')
    for did, w in words.items():
        ps = sorted(groups[did], key=lambda p: p['passage_index'])
        if not ps:
            warnings.append(f'{did}: tài liệu không tạo được passage')
            continue
        if [p['passage_index'] for p in ps] != list(range(1, len(ps)+1)):
            errors.append(f'{did}: passage_index không liên tục')
        if any(b['word_start'] < a['word_start'] for a, b in zip(ps, ps[1:])):
            errors.append(f'{did}: passage không theo thứ tự trong tài liệu')
        covered = set()
        for p in ps:
            covered.update(range(p['word_start'], p['word_start'] + p['word_count']))
        missing = len(w) - len(covered)
        # Văn bản luật: dòng tiêu đề Chương/Mục được bỏ khỏi passage (lưu trong trường `section`).
        if missing and dmap[did]['domain'] != 'law':
            errors.append(f'{did}: {missing} từ không thuộc passage nào')
        elif missing > 0.05 * len(w):
            warnings.append(f'{did}: {missing} từ (>5%) không thuộc passage nào')
        small = sum(p['word_count'] < 30 for p in ps)
        if small and dmap[did]['domain'] != 'law':
            warnings.append(f'{did}: {small} passage < 30 từ')
    duplicates = sum(n-1 for n in Counter(p['text'] for p in passages).values())
    print(f'Corpus: {manifest["corpus_version"]} | Documents: {len(docs)} | Passages: {len(passages)}')
    print(f'Chunk: {size} | Overlap: {overlap}')
    print('Documents/domain:', dict(Counter(d['domain'] for d in docs)))
    print('Passages/domain:', dict(Counter(p['domain'] for p in passages)))
    print('\nTitle | Words | Passages | Noise signals | Excluded-heading signals')
    for d in sorted(docs, key=lambda d: len(groups[d['doc_id']]), reverse=True):
        ps = groups[d['doc_id']]
        headings = sum(line.strip().casefold().rstrip(':').strip() in HEADINGS for line in d['text'].splitlines())
        print(f'{d["title"]} | {len(words[d["doc_id"]])} | {len(ps)} | {sum(bool(NOISE.search(p["text"])) for p in ps)} | {headings}')
    noise = sum(bool(NOISE.search(p['text'])) for p in passages)
    print(f'\nNoise signals: {noise}/{len(passages)} (chỉ dấu, không phải nhãn nhiễu chính xác)')
    print('Exact duplicate passages (extra copies):', duplicates)
    print(f'ERRORS: {len(errors)} | WARNINGS: {len(warnings)}')
    for x in errors[:20]: print('ERROR:', x)
    for x in warnings[:20]: print('WARNING:', x)
    print('STRUCTURE:', 'FAIL' if errors else 'PASS')
    return int(bool(errors))

if __name__ == '__main__':
    raise SystemExit(main())
