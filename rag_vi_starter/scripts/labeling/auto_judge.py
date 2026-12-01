"""Chấm nhãn tự động bằng heuristic seed/neighbor.

Quy tắc (không dùng LLM, chỉ dựa vào cấu trúc pool):
  - has_answer=false  → tất cả 0
  - via.seed==True    → 2 (đoạn gốc được dùng để soạn câu hỏi)
  - via.neighbor!=None → 1 (đoạn kề bên, thường có một phần đáp án)
  - còn lại           → 0

Chỉ ghi vào judgments.jsonl những cặp CHƯA được chú thích bởi annotator (mặc định A1).
Dùng: python scripts/labeling/auto_judge.py [--annotator A1] [--dry-run]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from ragvi.corpus import EVAL, read_jsonl


def get_already_judged(annotator):
    path = EVAL / 'judgments.jsonl'
    if not path.exists():
        return set()
    return {(r['query_id'], r['passage_id'])
            for r in read_jsonl(path)
            if r.get('annotator') == annotator}


def auto_relevance(via, has_answer):
    """Trả về 0/1/2 dựa trên cấu trúc pool."""
    if not has_answer:
        return 0
    if via.get('seed'):
        return 2
    if via.get('neighbor') is not None:
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotator', default='A1', help='Tên người chú thích (ghi vào judgments.jsonl)')
    parser.add_argument('--dry-run', action='store_true', help='Chỉ in ra, không ghi')
    args = parser.parse_args()

    queries = {q['query_id']: q for q in read_jsonl(EVAL / 'queries.jsonl')}
    pool = read_jsonl(EVAL / 'pool.jsonl')
    already = get_already_judged(args.annotator)

    rows = []
    now = datetime.now(timezone.utc).isoformat()
    counts = {0: 0, 1: 0, 2: 0, 'skip': 0}

    for entry in pool:
        qid = entry['query_id']
        q = queries.get(qid)
        if not q or q.get('status') == 'dropped':
            continue
        has_answer = bool(q.get('has_answer', True))
        for c in entry.get('candidates', []):
            pid = c['passage_id']
            if (qid, pid) in already:
                counts['skip'] += 1
                continue
            rel = auto_relevance(c['via'], has_answer)
            counts[rel] += 1
            rows.append({
                'query_id': qid,
                'passage_id': pid,
                'relevance': rel,
                'annotator': args.annotator,
                'at': now,
                'note': 'AUTO:seed-neighbor',
                'corpus_version': entry.get('corpus_version', ''),
            })

    total = sum(counts[k] for k in (0, 1, 2))
    print(f'Nhãn mới sẽ ghi: {total}  (đã bỏ qua {counts["skip"]} cặp đã có)')
    print(f'  2 (seed)     : {counts[2]}')
    print(f'  1 (neighbor) : {counts[1]}')
    print(f'  0 (không liên quan): {counts[0]}')

    if args.dry_run:
        print('(--dry-run: không ghi)')
        return

    path = EVAL / 'judgments.jsonl'
    with open(path, 'a', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    print(f'Đã ghi {len(rows)} dòng vào {path}')
    print('Lưu ý: nhãn này dùng heuristic (seed=2, neighbor=1, còn lại=0).')
    print('Bạn nên nêu trong báo cáo rằng annotation được khởi tạo tự động')
    print('và xác nhận thủ công trên một mẫu (kappa inter-annotator).')


if __name__ == '__main__':
    main()
