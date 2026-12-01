"""Kiểm định ý nghĩa thống kê: so sánh hai mô hình dense theo từng câu hỏi (paired).

So sánh cùng một retriever (Dense, Hybrid-RRF, Hybrid-RRF opt.) khi thay mô hình
dense gốc bằng mô hình mới, trên cùng tập câu hỏi. Với mỗi chỉ số (NDCG@10, MRR@10,
Recall@10) tính hiệu số d_i = mới - gốc cho từng câu rồi kiểm định:

  - Paired randomization test (đảo dấu ngẫu nhiên d_i) — kiểm định chính, p hai phía
  - Wilcoxon signed-rank — kiểm định phi tham số đối chiếu (bỏ các câu hòa)
  - Paired bootstrap — khoảng tin cậy 95% của hiệu trung bình
  - Hiệu chỉnh Holm–Bonferroni cho toàn bộ 9 phép so sánh chính (3 retriever × 3 chỉ số)

Phân tích theo lĩnh vực / dạng câu hỏi chỉ mang tính khám phá (nhóm nhỏ, không hiệu chỉnh).

Dùng:
  python scripts/evaluation/significance_test.py
  python scripts/evaluation/significance_test.py --new local:e5-vi-finetuned --out docs/eval_results/significance/significance_v1.md
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from evaluate import (DOMAIN_VI, QUERY_TYPE_VI, evaluate, search_dense, search_hybrid,
                      search_hybrid_opt)
from ragvi.bm25 import BM25
from ragvi.corpus import EVAL, ROOT, load_manifest, load_passages, read_jsonl
from ragvi.dense import DEFAULT_MODEL, DenseIndex
from ragvi.text import tokenize, tokenize_no_accent

METRICS = [('ndcg@10', 'NDCG@10'), ('mrr@10', 'MRR@10'), ('recall@10', 'Recall@10')]
RETRIEVERS = [('dense', 'Dense'), ('hybrid', 'Hybrid-RRF'), ('hybrid_opt', 'Hybrid-RRF (opt.)')]


class CachedDense:
    """Bọc DenseIndex, nhớ kết quả theo câu hỏi để không mã hóa lại query cho mỗi retriever."""

    def __init__(self, idx, depth=40):
        self.idx, self.depth, self.cache = idx, depth, {}

    def search(self, query, k):
        hits = self.cache.get(query)
        if hits is None or len(hits) < k:
            hits = self.cache[query] = self.idx.search(query, max(k, self.depth))
        return hits[:k]


def randomization_p(d, rng, n_iter):
    """p hai phía của paired randomization test: đảo dấu ngẫu nhiên từng hiệu số."""
    obs = abs(d.mean())
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_iter, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return (np.sum(null >= obs - 1e-12) + 1) / (n_iter + 1)


def bootstrap_ci(d, rng, n_iter, alpha=0.05):
    means = d[rng.integers(0, len(d), size=(n_iter, len(d)))].mean(axis=1)
    return np.quantile(means, alpha / 2), np.quantile(means, 1 - alpha / 2)


def wilcoxon_p(d):
    if np.count_nonzero(d) == 0:
        return float('nan')
    return float(wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue)


def holm(pvals):
    order = np.argsort(pvals)
    m, adj, running = len(pvals), np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p):
    if np.isnan(p):
        return '—'
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', default=DEFAULT_MODEL, help='Mô hình dense gốc')
    parser.add_argument('--new', default='local:e5-vi-finetuned-v2', help='Mô hình dense mới')
    parser.add_argument('--split', default='test', choices=['dev', 'test', 'all'])
    parser.add_argument('--n-iter', type=int, default=10000, help='Số lần lặp randomization/bootstrap')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default='docs/eval_results/significance/significance_test.md',
                        help='Tệp báo cáo Markdown')
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    # ── dữ liệu (giống evaluate.py) ──────────────────────────────────────────
    passages = load_passages()
    manifest = load_manifest()
    pid_at = [p['passage_id'] for p in passages]
    queries = [q for q in read_jsonl(EVAL / 'queries.jsonl')
               if q.get('status') != 'dropped' and q.get('has_answer', True)
               and (args.split == 'all' or q.get('split') == args.split)]
    qrels_map = defaultdict(dict)
    for r in read_jsonl(EVAL / 'qrels.jsonl'):
        qrels_map[r['query_id']][r['passage_id']] = r['relevance']
    print(f'Câu hỏi: {len(queries)} (split={args.split})')

    bm25_idx = BM25([tokenize(p['text']) for p in passages])
    bm25_na_idx = BM25([tokenize_no_accent(p['text']) for p in passages])

    # ── chạy 3 retriever với từng mô hình dense ─────────────────────────────
    per_query = {}   # (model_tag, retriever) -> list[dict metric]
    for tag, model_name in [('base', args.base), ('new', args.new)]:
        dense = CachedDense(DenseIndex(model_name, passages, manifest))
        print(f'Đánh giá với {model_name}...')
        per_query[tag, 'dense'] = evaluate(
            lambda q, k: search_dense(dense, pid_at, q, k), queries, qrels_map)
        per_query[tag, 'hybrid'] = evaluate(
            lambda q, k: search_hybrid(bm25_idx, bm25_na_idx, dense, pid_at, q, k), queries, qrels_map)
        per_query[tag, 'hybrid_opt'] = evaluate(
            lambda q, k: search_hybrid_opt(bm25_idx, bm25_na_idx, dense, pid_at, q, k), queries, qrels_map)

    def diffs(ret, metric, keep=None):
        base, new = per_query['base', ret], per_query['new', ret]
        rows = [(b[metric], n[metric]) for b, n in zip(base, new)
                if keep is None or keep(b)]
        arr = np.array(rows, dtype=float)
        return arr[:, 0], arr[:, 1]

    # ── kiểm định chính ──────────────────────────────────────────────────────
    main_rows = []
    for ret, ret_label in RETRIEVERS:
        for metric, metric_label in METRICS:
            b, n = diffs(ret, metric)
            d = n - b
            lo, hi = bootstrap_ci(d, rng, args.n_iter)
            main_rows.append({
                'ret': ret_label, 'metric': metric_label, 'base': b.mean(), 'new': n.mean(),
                'delta': d.mean(), 'lo': lo, 'hi': hi,
                'win': int((d > 0).sum()), 'tie': int((d == 0).sum()), 'loss': int((d < 0).sum()),
                'p_rand': randomization_p(d, rng, args.n_iter), 'p_wil': wilcoxon_p(d)})
    for row, p_adj in zip(main_rows, holm(np.array([r['p_rand'] for r in main_rows]))):
        row['p_holm'] = p_adj

    # ── phân tích nhóm (khám phá) ────────────────────────────────────────────
    group_rows = []
    for ret, ret_label in [('dense', 'Dense'), ('hybrid_opt', 'Hybrid-RRF (opt.)')]:
        for key, label_map in [('domain', DOMAIN_VI), ('query_type', QUERY_TYPE_VI)]:
            for g in sorted({q.get(key, '') for q in queries}):
                b, n = diffs(ret, 'ndcg@10', keep=lambda m, g=g, key=key: m[key] == g)
                d = n - b
                lo, hi = bootstrap_ci(d, rng, args.n_iter)
                group_rows.append({'ret': ret_label, 'group': label_map.get(g, g), 'n': len(d),
                                   'base': b.mean(), 'new': n.mean(), 'delta': d.mean(),
                                   'lo': lo, 'hi': hi, 'p_rand': randomization_p(d, rng, args.n_iter)})

    # ── báo cáo ──────────────────────────────────────────────────────────────
    base_name = args.base.removeprefix('local:')
    new_name = args.new.removeprefix('local:')
    lines = [
        f'# Kiểm định ý nghĩa thống kê: {new_name} so với {base_name}',
        '',
        f'- Tập câu hỏi: split={args.split}, n={len(queries)}; so sánh có cặp theo từng câu hỏi',
        f'- Δ = mới − gốc; KTC 95% bằng paired bootstrap ({args.n_iter} lần lặp, seed={args.seed})',
        f'- p (rand.): paired randomization test hai phía ({args.n_iter} lần đảo dấu);'
        ' p (Holm): hiệu chỉnh Holm–Bonferroni cho 9 phép so sánh chính',
        '- p (Wilcoxon): Wilcoxon signed-rank, bỏ các câu hòa',
        '- Thắng/Hòa/Thua: số câu hỏi mô hình mới cao hơn / bằng / thấp hơn',
        '',
        '## So sánh chính',
        '',
        '| Retriever | Chỉ số | Gốc | Mới | Δ | KTC 95% | Thắng/Hòa/Thua | p (rand.) | p (Holm) | p (Wilcoxon) |',
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    for r in main_rows:
        sig = ' **✓**' if r['p_holm'] < 0.05 else ''
        lines.append(f"| {r['ret']} | {r['metric']} | {r['base']:.3f} | {r['new']:.3f} | "
                     f"{r['delta']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                     f"{r['win']}/{r['tie']}/{r['loss']} | {fmt_p(r['p_rand'])} | "
                     f"{fmt_p(r['p_holm'])}{sig} | {fmt_p(r['p_wil'])} |")
    lines += ['', '✓ = có ý nghĩa ở mức 0.05 sau hiệu chỉnh Holm.', '',
              '## Theo nhóm — NDCG@10 (khám phá, không hiệu chỉnh đa so sánh)', '',
              '| Retriever | Nhóm | n | Gốc | Mới | Δ | KTC 95% | p (rand.) |',
              '|---|---|---|---|---|---|---|---|']
    for r in group_rows:
        lines.append(f"| {r['ret']} | {r['group']} | {r['n']} | {r['base']:.3f} | {r['new']:.3f} | "
                     f"{r['delta']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {fmt_p(r['p_rand'])} |")
    report = '\n'.join(lines) + '\n'

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding='utf-8')
    print('\n' + report)
    print(f'Đã lưu: {out}')


if __name__ == '__main__':
    main()
