"""Nhập một đợt câu hỏi soạn sẵn (vd. do LLM sinh) vào data/eval/queries.jsonl, có kiểm tra.

Mỗi dòng của tệp đầu vào: {"source_passage_id", "query", "query_type", ["has_answer"], ["domain"], ["rationale"]}.
`rationale` (đáp án nằm ở đâu) chỉ lưu trong tệp nháp để truy vết, KHÔNG đưa vào queries.jsonl
để người chấm nhãn không bị dẫn dắt.

Kiểm tra: passage tồn tại, dạng hợp lệ, câu không dấu <=> dạng no_diacritics, không trùng câu đã có,
độ khớp với đoạn nguồn (cùng thước đo với cảnh báo "lệch đề" của annotate_app).
Mặc định chỉ chạy thử (--dry-run); thêm --write để ghi. Nên tắt annotate_app khi ghi.
"""
import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding='utf-8')

from ragvi.corpus import DOMAINS, EVAL, QUERY_TYPES, read_jsonl, write_jsonl_atomic  # noqa: E402
from ragvi.text import strip_accents  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('file', type=Path)
    parser.add_argument('--origin', required=True, choices=['llm', 'human'], help='Nguồn gốc câu hỏi (ghi vào dữ liệu để báo cáo)')
    parser.add_argument('--author', required=True, help='vd. LLM:claude-opus-5.5')
    parser.add_argument('--write', action='store_true', help='Ghi vào queries.jsonl (mặc định chỉ kiểm tra)')
    args = parser.parse_args()

    from annotate_app import State  # dùng lại cùng logic kiểm tra lệch đề
    state = State(annotator='import')
    drafts = read_jsonl(args.file)
    existing = read_jsonl(EVAL / 'queries.jsonl')
    seen = {q['query'].casefold() for q in existing if q.get('status') != 'dropped'}
    n = max([int(m[1]) for q in existing if (m := re.match(r'Q(\d+)$', q['query_id']))] + [0])
    new, errors, warnings = [], [], []
    now = datetime.now(timezone.utc).isoformat()
    for i, d in enumerate(drafts, 1):
        text = ' '.join(str(d.get('query', '')).split())
        seed, qtype = d.get('source_passage_id'), d.get('query_type')
        has_answer = bool(d.get('has_answer', True))
        tag = f'dòng {i} "{text[:50]}"'
        if qtype not in QUERY_TYPES:
            errors.append(f'{tag}: dạng không hợp lệ {qtype!r}')
            continue
        if has_answer and seed not in state.by_id:
            errors.append(f'{tag}: source_passage_id không tồn tại: {seed}')
            continue
        domain = state.by_id[seed]['domain'] if seed else d.get('domain')
        if domain not in DOMAINS:
            errors.append(f'{tag}: thiếu/sai lĩnh vực')
            continue
        if text.casefold() in seen:
            errors.append(f'{tag}: trùng câu đã có')
            continue
        plain = strip_accents(text) == text
        if plain != (qtype == 'no_diacritics'):
            warnings.append(f'{tag}: câu {"không" if plain else "có"} dấu nhưng dạng là {qtype}')
        if seed:
            check = state.check_query({'query': text, 'source_passage_id': seed})
            if check['warn']:
                warnings.append(f'{tag}: độ khớp với đoạn nguồn thấp ({check["coverage"]}) -> kiểm tra lệch đề')
        n += 1
        seen.add(text.casefold())
        new.append({'query_id': f'Q{n:04d}', 'query': text, 'domain': domain, 'query_type': qtype,
                    'has_answer': has_answer, 'source_passage_id': seed if has_answer else None, 'split': None,
                    'author': args.author, 'origin': args.origin, 'source_file': args.file.as_posix(),
                    'created_at': now, 'note': None})

    for e in errors:
        print('LỖI   :', e)
    for w in warnings:
        print('CẢNH BÁO:', w)
    from collections import Counter
    print(f'Hợp lệ: {len(new)}/{len(drafts)} | theo lĩnh vực: {dict(Counter(q["domain"] for q in new))}')
    print('Theo dạng:', dict(Counter(q['query_type'] for q in new)), '| không có đáp án:', sum(not q['has_answer'] for q in new))
    if errors:
        raise SystemExit('Có lỗi -> chưa ghi gì. Sửa tệp nháp rồi chạy lại.')
    if args.write:
        write_jsonl_atomic(EVAL / 'queries.jsonl', existing + new)
        print(f'Đã ghi {len(new)} câu: {new[0]["query_id"]}..{new[-1]["query_id"]}')
    else:
        print('(Chạy thử — thêm --write để ghi)')


if __name__ == '__main__':
    main()
