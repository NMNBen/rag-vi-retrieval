"""Tạo mẫu kiểm tra nhãn thủ công (người gán nhãn thứ hai, chấm mù).

Mẫu: N câu hỏi split=test mỗi lĩnh vực (mặc định 15 × 4 = 60), chọn ngẫu nhiên có seed.
Ứng viên cần chấm cho mỗi câu = hợp của top-K của cả 5 retriever (BM25, BM25-noaccent, Dense,
Hybrid-RRF, Adaptive Hybrid) ∪ mọi passage đang có nhãn liên quan (A1, rel > 0).
Lấy hợp của mọi retriever để so sánh các phương pháp bằng nhãn mới một cách công bằng
(không chỉ ưu tiên ứng viên của một hệ thống).

Đầu ra: data/eval/audit_sample.json — annotate_app.py --audit dùng tệp này. Tệp có kèm
thông tin nguồn gốc ứng viên (hạng theo từng retriever, nhãn A1) để phân tích sau;
người chấm KHÔNG nên mở tệp này trước khi chấm xong (giữ chấm mù).

Dùng:
  python scripts/labeling/make_audit_sample.py
  python scripts/labeling/make_audit_sample.py --per-domain 15 --top-k 5 --seed 42
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from ragvi import retrievers
from ragvi.bm25 import BM25
from ragvi.corpus import DOMAINS, EVAL, load_manifest, load_passages, read_jsonl
from ragvi.dense import DenseIndex
from ragvi.text import tokenize, tokenize_no_accent

OUT = EVAL / 'audit_sample.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--per-domain', type=int, default=15)
    parser.add_argument('--top-k', type=int, default=5, help='Top-K của mỗi retriever đưa vào ứng viên')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dense-model', default='local:e5-vi-finetuned-v2')
    parser.add_argument('--force', action='store_true', help='Ghi đè mẫu đã có (mất liên kết với nhãn đã chấm)')
    args = parser.parse_args()

    if OUT.exists() and not args.force:
        sys.exit(f'{OUT} đã tồn tại. Dùng --force nếu thật sự muốn tạo lại mẫu.')

    passages = load_passages()
    manifest = load_manifest()
    pid_at = [p['passage_id'] for p in passages]
    queries = [q for q in read_jsonl(EVAL / 'queries.jsonl')
               if q.get('split') == 'test' and q.get('status') != 'dropped' and q.get('has_answer', True)]
    qrels = defaultdict(dict)
    for r in read_jsonl(EVAL / 'qrels.jsonl'):
        qrels[r['query_id']][r['passage_id']] = r['relevance']

    # ── chọn mẫu phân tầng theo lĩnh vực ─────────────────────────────────────
    rng = random.Random(args.seed)
    sample = []
    for d in DOMAINS:
        pool = sorted((q for q in queries if q.get('domain') == d), key=lambda q: q['query_id'])
        sample += rng.sample(pool, min(args.per_domain, len(pool)))

    # ── ứng viên: hợp top-K của 5 retriever ∪ nhãn A1 ───────────────────────
    bm25 = BM25([tokenize(p['text']) for p in passages])
    bm25_na = BM25([tokenize_no_accent(p['text']) for p in passages])
    dense = DenseIndex(args.dense_model, passages, manifest)
    runs = {
        'bm25': lambda q, k: retrievers.bm25_search(bm25, q, k),
        'bm25_na': lambda q, k: retrievers.bm25_noaccent_search(bm25_na, q, k),
        'dense': lambda q, k: dense.search(q, k),
        'hybrid': lambda q, k: retrievers.hybrid_search(bm25, bm25_na, dense, q, k),
        'hybrid_opt': lambda q, k: retrievers.hybrid_opt_search(bm25, bm25_na, dense, q, k),
    }
    items = []
    for q in sample:
        ranks = defaultdict(dict)   # pid -> {retriever: rank}
        for name, fn in runs.items():
            for rank, (i, _) in enumerate(fn(q['query'], args.top_k), 1):
                ranks[pid_at[i]][name] = rank
        a1 = {pid: r for pid, r in qrels[q['query_id']].items() if r > 0}
        cands = sorted(set(ranks) | set(a1))
        items.append({'query_id': q['query_id'], 'domain': q['domain'], 'query_type': q.get('query_type'),
                      'candidates': cands,
                      'provenance': {pid: {'ranks': ranks.get(pid, {}), 'a1': qrels[q['query_id']].get(pid, 0)}
                                     for pid in cands}})

    n_pairs = sum(len(it['candidates']) for it in items)
    OUT.write_text(json.dumps({
        'created_at': datetime.now(timezone.utc).isoformat(), 'seed': args.seed,
        'per_domain': args.per_domain, 'top_k': args.top_k, 'dense_model': args.dense_model,
        'corpus_version': manifest['corpus_version'], 'retrievers': list(runs),
        'n_queries': len(items), 'n_pairs': n_pairs, 'queries': items,
    }, ensure_ascii=False, indent=1), encoding='utf-8')

    sizes = [len(it['candidates']) for it in items]
    print(f'Mẫu: {len(items)} câu hỏi | {n_pairs} cặp cần chấm | '
          f'trung bình {n_pairs / len(items):.1f} passage/câu (ít nhất {min(sizes)}, nhiều nhất {max(sizes)})')
    print('Theo lĩnh vực:', dict(Counter(it['domain'] for it in items)))
    print('Theo dạng câu hỏi:', dict(Counter(it['query_type'] for it in items)))
    print(f'Ước tính thời gian chấm (~10 giây/cặp): ~{n_pairs * 10 / 3600:.1f} giờ')
    print(f'Đã lưu: {OUT}')


if __name__ == '__main__':
    main()
