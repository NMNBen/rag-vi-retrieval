"""Xuất dữ liệu huấn luyện bi-encoder từ qrels.

Chiến lược:
  - Câu hỏi: chỉ dùng split=dev (giữ split=test cho đánh giá)
  - Positive: passage relevance=2 (seed — câu hỏi viết từ passage này)
  - Hard negatives: lấy từ pool, ưu tiên passage dense/BM25 trả về cao
    nhưng có relevance=0 (không phải seed và không phải neighbor)

Output:
  data/train/triplets.jsonl  — một dòng/câu hỏi:
    {"query": "...", "positive": "...", "negatives": ["...", ...]}
  data/train/pairs_pos.jsonl — cặp (query, positive) không có negative:
    {"query": "...", "passage": "...", "label": 1}

Dùng:
  python scripts/training/export_training_data.py
  python scripts/training/export_training_data.py --split dev --neg-per-query 7 --min-rank 1
  python scripts/training/export_training_data.py --split all   # cả dev+test (không khuyến nghị)
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from ragvi.corpus import EVAL, ROOT, index_text, load_passages, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', default='dev', choices=['dev', 'test', 'all'],
                        help='Split câu hỏi dùng để train (mặc định: dev)')
    parser.add_argument('--neg-per-query', type=int, default=7,
                        help='Số hard negative tối đa mỗi câu hỏi (mặc định: 7)')
    parser.add_argument('--min-neg-rank', type=int, default=1,
                        help='Chỉ lấy negative từ rank >= N của BM25/dense (tránh FN ở top-1)')
    parser.add_argument('--out-dir', default='data/train',
                        help='Thư mục xuất (mặc định: data/train)')
    parser.add_argument('--text-only', action='store_true',
                        help='Chỉ dùng nội dung passage. Mặc định ghép tiêu đề + mục như index_text, '
                             'vì evaluate.py/DenseIndex mã hóa passage theo định dạng đó')
    args = parser.parse_args()

    # ── nạp dữ liệu ──────────────────────────────────────────────────────────
    passages = {p['passage_id']: p for p in load_passages()}
    all_queries = read_jsonl(EVAL / 'queries.jsonl')
    pool_entries = {e['query_id']: e for e in read_jsonl(EVAL / 'pool.jsonl')}
    judgments = defaultdict(dict)   # qid -> {pid: rel}
    for j in read_jsonl(EVAL / 'judgments.jsonl'):
        judgments[j['query_id']][j['passage_id']] = j['relevance']

    # ── lọc câu hỏi theo split ───────────────────────────────────────────────
    if args.split == 'all':
        queries = [q for q in all_queries if q.get('status') != 'dropped' and q.get('has_answer', True)]
    else:
        queries = [q for q in all_queries
                   if q.get('status') != 'dropped'
                   and q.get('has_answer', True)
                   and q.get('split') == args.split]

    if not queries:
        sys.exit(f'Không có câu hỏi nào trong split={args.split}.')

    def passage_text(pid):
        p = passages.get(pid)
        if p is None:
            return None
        return p['text'] if args.text_only else index_text(p)

    # ── xây dựng triplets ────────────────────────────────────────────────────
    triplets, pairs_pos = [], []
    stats = {'total': 0, 'has_positive': 0, 'skipped_no_pos': 0, 'skipped_no_passage': 0,
             'neg_sourced': defaultdict(int)}

    for q in queries:
        qid = q['query_id']
        stats['total'] += 1

        # Positive: chỉ lấy relevance=2 (seed)
        rels = judgments.get(qid, {})
        pos_pids = [pid for pid, r in rels.items() if r == 2]
        if not pos_pids:
            stats['skipped_no_pos'] += 1
            continue

        pos_pid = pos_pids[0]  # luôn có đúng 1 seed
        pos_text = passage_text(pos_pid)
        if pos_text is None:
            stats['skipped_no_passage'] += 1
            continue

        stats['has_positive'] += 1
        pairs_pos.append({'query': q['query'], 'passage': pos_text, 'label': 1})

        # Hard negatives: từ pool, relevance=0, rank thấp trong BM25/dense
        entry = pool_entries.get(qid)
        if not entry:
            triplets.append({'query': q['query'], 'positive': pos_text, 'negatives': []})
            continue

        # Tính rank tổng hợp cho mỗi ứng viên (nhỏ hơn = xuất hiện ở rank cao hơn trong retriever)
        cand_rank = {}
        for c in entry.get('candidates', []):
            pid = c['passage_id']
            if rels.get(pid, 0) > 0:   # skip positives (seed + neighbor)
                continue
            via = c.get('via', {})
            ranks = [v for k, v in via.items()
                     if k in ('bm25', 'bm25_noaccent', 'dense') and isinstance(v, int)]
            if not ranks:
                continue
            best_rank = min(ranks)
            if best_rank < args.min_neg_rank:
                continue
            cand_rank[pid] = best_rank
            # theo dõi nguồn
            for src in ('bm25', 'bm25_noaccent', 'dense'):
                if src in via and isinstance(via[src], int):
                    stats['neg_sourced'][src] += 1

        # Sắp xếp theo rank tăng dần (rank nhỏ = khó nhất)
        sorted_negs = sorted(cand_rank, key=cand_rank.get)[:args.neg_per_query]
        neg_texts = [t for pid in sorted_negs if (t := passage_text(pid)) is not None]

        triplets.append({'query': q['query'], 'positive': pos_text, 'negatives': neg_texts})

    # ── xuất file ────────────────────────────────────────────────────────────
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    out_triplets = out / 'triplets.jsonl'
    out_pairs = out / 'pairs_pos.jsonl'

    with out_triplets.open('w', encoding='utf-8', newline='\n') as f:
        for t in triplets:
            f.write(json.dumps(t, ensure_ascii=False) + '\n')

    with out_pairs.open('w', encoding='utf-8', newline='\n') as f:
        for p in pairs_pos:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')

    # ── báo cáo ──────────────────────────────────────────────────────────────
    with_neg = sum(1 for t in triplets if t['negatives'])
    avg_neg = sum(len(t['negatives']) for t in triplets) / max(1, len(triplets))
    print(f'Split={args.split} | Câu hỏi: {stats["total"]} | có positive (rel=2): {stats["has_positive"]}')
    print(f'  Bỏ qua: không có positive={stats["skipped_no_pos"]}, '
          f'passage bị xóa khỏi corpus={stats["skipped_no_passage"]}')
    print(f'Triplets: {len(triplets)} | có hard negative: {with_neg} | trung bình neg/câu: {avg_neg:.1f}')
    print(f'Hard negative theo nguồn: {dict(stats["neg_sourced"])}')
    print(f'\nĐã xuất:')
    print(f'  {out_triplets}  ({len(triplets)} dòng)')
    print(f'  {out_pairs}  ({len(pairs_pos)} dòng)')
    print(f'\nDùng triplets.jsonl để train bi-encoder (sentence-transformers MultipleNegativesRankingLoss).')
    print(f'Dùng pairs_pos.jsonl nếu cần train với CrossEncoderBCELoss (chỉ cặp dương).')


if __name__ == '__main__':
    main()
