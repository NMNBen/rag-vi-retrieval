"""Tạo pool passage ứng viên cho mỗi câu hỏi để gán nhãn (pooling kiểu TREC).

Mỗi câu hỏi: hợp top-k của BM25 (có dấu), BM25 (không dấu), Dense + passage nguồn (seed)
và passage kề nó (+/- neighbors). Người gán nhãn chấm TẤT CẢ ứng viên trong pool.

- Chạy lại an toàn: chỉ THÊM ứng viên, không xóa ứng viên/nhãn đã có.
- Hạn chế (ghi vào báo cáo): passage liên quan nằm ngoài mọi top-k sẽ bị coi là không liên quan
  (pooling bias); giảm bằng k đủ lớn + nút "Tìm thêm" trong công cụ gán nhãn.
- Nên tắt annotate_app trước khi chạy để tránh hai tiến trình cùng ghi pool.jsonl.
"""
import argparse
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from ragvi.bm25 import BM25  # noqa: E402
from ragvi.corpus import EVAL, index_text, load_manifest, load_passages, read_jsonl, write_jsonl_atomic  # noqa: E402
from ragvi.text import tokenize, tokenize_no_accent  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--k', type=int, default=10, help='Số kết quả lấy từ mỗi hệ thống')
    parser.add_argument('--neighbors', type=int, default=1, help='Số passage kề seed mỗi phía')
    parser.add_argument('--dense-model', default=None, help='Mặc định intfloat/multilingual-e5-base')
    parser.add_argument('--no-dense', action='store_true', help='Chỉ dùng BM25 (khi chưa cài torch)')
    args = parser.parse_args()

    manifest, passages = load_manifest(), load_passages()
    pid_to_idx = {p['passage_id']: i for i, p in enumerate(passages)}
    by_doc_index = {(p['doc_id'], p['passage_index']): p['passage_id'] for p in passages}
    queries = [q for q in read_jsonl(EVAL / 'queries.jsonl') if q.get('status') != 'dropped']
    if not queries:
        raise SystemExit('Chưa có câu hỏi trong data/eval/queries.jsonl (soạn bằng scripts/labeling/annotate_app.py).')
    pool_path = EVAL / 'pool.jsonl'
    pool = {e['query_id']: e for e in read_jsonl(pool_path)}
    stale = [qid for qid, e in pool.items() if e['passages_sha256'] != manifest['passages_sha256']]
    if stale:
        raise SystemExit(f'Corpus đã đổi so với pool của {len(stale)} câu hỏi -> passage_id/nhãn có thể sai. Dừng.')

    texts = [index_text(p) for p in passages]
    print('BM25: lập chỉ mục...')
    bm25 = BM25([tokenize(t) for t in texts])
    bm25_na = BM25([tokenize_no_accent(t) for t in texts])
    dense = None
    if not args.no_dense:
        from ragvi.dense import DEFAULT_MODEL, DenseIndex
        dense = DenseIndex(args.dense_model or DEFAULT_MODEL, passages, manifest)

    seed_hits, added_total, now = Counter(), 0, datetime.now(timezone.utc).isoformat()
    for q in queries:
        entry = pool.setdefault(q['query_id'], {
            'query_id': q['query_id'], 'corpus_version': manifest['corpus_version'],
            'passages_sha256': manifest['passages_sha256'], 'candidates': []})
        if entry.get('pooled_query') and entry['pooled_query'] != q['query']:
            print(f'CẢNH BÁO {q["query_id"]}: câu hỏi đã sửa sau lần pool trước; kiểm tra lại nhãn cũ.')
        cands = {c['passage_id']: c['via'] for c in entry['candidates']}
        before = len(cands)

        def add(pid, system, value):
            cands.setdefault(pid, {})[system] = value

        runs = {'bm25': bm25.search(tokenize(q['query']), args.k),
                'bm25_noaccent': bm25_na.search(tokenize_no_accent(q['query']), args.k)}
        if dense:
            runs['dense'] = dense.search(q['query'], args.k)
        for system, results in runs.items():
            for rank, (i, _score) in enumerate(results, 1):
                add(passages[i]['passage_id'], system, rank)
        seed = q.get('source_passage_id')
        if seed:
            if seed not in pid_to_idx:
                print(f'CẢNH BÁO {q["query_id"]}: seed {seed} không có trong corpus')
            else:
                add(seed, 'seed', True)
                sp = passages[pid_to_idx[seed]]
                for d in range(-args.neighbors, args.neighbors + 1):
                    nb = by_doc_index.get((sp['doc_id'], sp['passage_index'] + d))
                    if d and nb:
                        add(nb, 'neighbor', d)
                for system, results in runs.items():
                    seed_hits[system] += any(passages[i]['passage_id'] == seed for i, _ in results)
                seed_hits['_with_seed'] += 1
        entry['candidates'] = [{'passage_id': pid, 'via': via} for pid, via in cands.items()]
        entry['pooled_query'] = q['query']
        entry['config'] = {'k': args.k, 'neighbors': args.neighbors,
                           'dense_model': dense.model_name if dense else None}
        if len(cands) > before or 'updated_at' not in entry:
            entry['updated_at'] = now
        added_total += len(cands) - before

    write_jsonl_atomic(pool_path, sorted(pool.values(), key=lambda e: e['query_id']))
    sizes = [len(pool[q['query_id']]['candidates']) for q in queries]
    print(f'Pool: {len(queries)} câu hỏi | thêm {added_total} ứng viên | trung bình {sum(sizes) / len(sizes):.1f}/câu '
          f'| tổng {sum(sizes)} cặp cần chấm -> {pool_path.relative_to(EVAL.parents[1])}')
    if seed_hits['_with_seed']:
        n = seed_hits['_with_seed']
        print(f'Tỷ lệ passage nguồn nằm trong top-{args.k} (chỉ để tham khảo, KHÔNG phải kết quả đánh giá):')
        for system in runs:
            print(f'  {system:14} {seed_hits[system]}/{n} = {seed_hits[system] / n:.0%}')


if __name__ == '__main__':
    main()
