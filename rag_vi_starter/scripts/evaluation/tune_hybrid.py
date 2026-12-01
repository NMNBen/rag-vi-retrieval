"""Tối ưu Hybrid-RRF: so sánh nhiều cấu hình trên dev split, kiểm tra trên test.

Phương pháp:
  1. Chạy các cấu hình có nguyên tắc (không grid search) trên dev
  2. Chọn cấu hình tốt nhất theo NDCG@10
  3. Báo cáo kết quả trên test để tránh overfitting
Ghi chú: trọng số được chọn lần đầu trên bộ thử nghiệm ban đầu (dev 14 / test 34 câu),
sau đó kiểm tra lại trên bộ đầy đủ (dev 310 / test 696) với e5-base gốc. Không chạy lại
với mô hình fine-tune vì mô hình đó đã được huấn luyện trên chính tập dev.

Dùng: python scripts/evaluation/tune_hybrid.py [--no-dense]
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from ragvi.bm25 import BM25
from ragvi.corpus import EVAL, load_manifest, load_passages, read_jsonl
from ragvi.text import strip_accents, tokenize, tokenize_no_accent

# Nhập các hàm metric dùng chung từ evaluate.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (DOMAIN_VI, K_VALUES, MRR_K, NDCG_K, QUERY_TYPE_VI,
                      compute_metrics, evaluate, print_breakdown, print_table,
                      summarize, _mean)

# ── Phát hiện đặc trưng query (không dùng nhãn gold) ─────────────────────────
# Mẫu tham chiếu: "Điều 16", "60/2024", "năm 2023", "số 24"
_RE_REF = re.compile(
    r'Điều\s*\d+|'           # điều khoản
    r'\d+/\d{4}|'            # số/năm (vd. 60/2024)
    r'năm\s+\d{4}|'          # năm XXXX
    r'\bsố\s+\d+|'           # số X
    r'[A-Z]{2,}/[A-Z0-9-]+', # mã văn bản (vd. NĐ-CP)
    re.IGNORECASE
)


def detect(text):
    plain = strip_accents(text).casefold() == text.casefold()
    reference_like = bool(_RE_REF.search(text))
    short = len(tokenize(text)) <= 5          # keyword-like
    return {'no_diacritics': plain, 'reference': reference_like, 'short': short}


# ── Weighted RRF core ─────────────────────────────────────────────────────────
def weighted_rrf(pools_with_weights, k, rrf_k=60):
    """pools_with_weights: list of (ranked_list [(idx,score)], weight)"""
    scores = {}
    for ranked, w in pools_with_weights:
        for rank, (idx, _) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + w / (rrf_k + rank)
    return sorted(scores, key=scores.get, reverse=True)[:k]


# ── Các cấu hình ─────────────────────────────────────────────────────────────
def make_hybrid(name, desc, bm25_idx, bm25_na_idx, dense_idx, pid_at,
                rrf_k=60, **cfg):
    """Trả về (name, desc, retriever_fn)."""

    def retriever(query_text, k):
        f = detect(query_text)
        bm25_q  = bm25_idx.search(tokenize(query_text), k * 2)
        bm25_na = bm25_na_idx.search(tokenize_no_accent(query_text), k * 2)
        dense_q = dense_idx.search(query_text, k * 2) if dense_idx else []

        if f['no_diacritics']:
            # Dense mù với query không dấu → không dùng
            strategy = cfg.get('no_diac_strategy', 'bm25na_only')
            if strategy == 'bm25na_only':
                ranked = [pid_at[i] for i, _ in bm25_na][:k]
                return ranked
            else:  # bm25na + dense (cũ)
                pools = [(bm25_na, 1.0)]
                if dense_idx:
                    pools.append((dense_q, 1.0))
        elif f['reference']:
            w_bm25  = cfg.get('ref_w_bm25', 2.0)
            w_na    = cfg.get('ref_w_na', 1.0)
            w_dense = cfg.get('ref_w_dense', 0.5) if dense_idx else 0.0
            pools = [(bm25_q, w_bm25), (bm25_na, w_na)]
            if dense_idx and w_dense > 0:
                pools.append((dense_q, w_dense))
        else:
            w_bm25  = cfg.get('w_bm25', 1.0)
            w_na    = cfg.get('w_na', 0.5)
            w_dense = cfg.get('w_dense', 1.0) if dense_idx else 0.0
            pools = [(bm25_q, w_bm25), (bm25_na, w_na)]
            if dense_idx and w_dense > 0:
                pools.append((dense_q, w_dense))

        top_idxs = weighted_rrf(pools, k, rrf_k=rrf_k)
        return [pid_at[i] for i in top_idxs]

    return name, desc, retriever


CONFIGS = [
    # (name, desc, kwargs)
    ('A_baseline',   'Baseline (BM25+BM25na+Dense; no_diac→BM25na+Dense)',
     dict(no_diac_strategy='old',
          w_bm25=1.0, w_na=1.0, w_dense=1.0,
          ref_w_bm25=1.0, ref_w_na=1.0, ref_w_dense=1.0)),

    ('B_fix_nodiac', 'Fix no_diacritics (→BM25na only)',
     dict(no_diac_strategy='bm25na_only',
          w_bm25=1.0, w_na=1.0, w_dense=1.0,
          ref_w_bm25=1.0, ref_w_na=1.0, ref_w_dense=1.0)),

    ('C_dense_boost','Dense boost (w_dense=2 cho câu thường)',
     dict(no_diac_strategy='bm25na_only',
          w_bm25=1.0, w_na=0.5, w_dense=2.0,
          ref_w_bm25=1.0, ref_w_na=1.0, ref_w_dense=1.0)),

    ('D_ref_boost',  'Ref boost (BM25×2 cho câu tham chiếu)',
     dict(no_diac_strategy='bm25na_only',
          w_bm25=1.0, w_na=0.5, w_dense=2.0,
          ref_w_bm25=2.0, ref_w_na=1.0, ref_w_dense=0.5)),

    ('E_full',       'Full adaptive (D + rrf_k=30)',
     dict(no_diac_strategy='bm25na_only',
          w_bm25=1.0, w_na=0.5, w_dense=2.0,
          ref_w_bm25=2.0, ref_w_na=1.0, ref_w_dense=0.5,
          rrf_k=30)),
]


# ── In bảng so sánh cấu hình ─────────────────────────────────────────────────
def print_config_table(config_results, split_label):
    COL = 14
    print(f'\n{"="*72}')
    print(f'  So sánh cấu hình Hybrid — split={split_label}')
    print('='*72)
    h = f'{"Cấu hình":{COL}}{"R@5":>7}{"R@10":>7}{"R@20":>7}{"MRR@10":>8}{"NDCG@10":>9}{"N":>5}'
    print(h)
    print('─' * len(h))
    best_ndcg, best_name = 0, ''
    for name, desc, metrics in config_results:
        s = summarize(metrics)
        marker = ' ◄' if s['ndcg@10'] > best_ndcg else ''
        if s['ndcg@10'] > best_ndcg:
            best_ndcg, best_name = s['ndcg@10'], name
        row = (f'{name:{COL}}'
               f'{s["recall@5"]:7.3f}{s["recall@10"]:7.3f}{s["recall@20"]:7.3f}'
               f'{s["mrr@10"]:8.3f}{s["ndcg@10"]:9.3f}{s["n"]:5d}{marker}')
        print(row)
    print(f'\nTốt nhất (NDCG@10): {best_name} = {best_ndcg:.3f}')
    return best_name


def print_nodiac_detail(config_results):
    print('\n── Chi tiết câu không dấu ──')
    for name, desc, metrics in config_results:
        nd = [m for m in metrics if m['query_type'] == 'no_diacritics']
        if nd:
            print(f'  {name:14s}: NDCG@10={_mean(nd,"ndcg@10"):.3f}  Recall@10={_mean(nd,"recall@10"):.3f}  n={len(nd)}')


def plot_config_comparison(config_results, out_dir, split_label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({'font.family': 'DejaVu Sans',
                         'axes.spines.top': False, 'axes.spines.right': False})

    names = [r[0] for r in config_results]
    ndcg  = [summarize(r[2])['ndcg@10'] for r in config_results]
    recall10 = [summarize(r[2])['recall@10'] for r in config_results]
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(names)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, vals, metric_label in zip(axes, [ndcg, recall10], ['NDCG@10', 'Recall@10']):
        bars = ax.bar(names, vals, color=colors, zorder=2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric_label, fontsize=9)
        ax.set_title(f'{metric_label} theo cấu hình Hybrid (split={split_label})',
                     fontsize=10, fontweight='bold')
        ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', rotation=25)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'hybrid_configs_{split_label}.png'
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'  Lưu: {path}')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-dense', action='store_true', help='Bỏ qua Dense retriever')
    parser.add_argument('--out-dir', default='docs/eval_results/hybrid_tuning')
    args = parser.parse_args()

    print('Nạp corpus...')
    passages = load_passages()
    manifest = load_manifest()
    pid_at = [p['passage_id'] for p in passages]

    print('Xây BM25...')
    bm25_idx    = BM25([tokenize(p['text']) for p in passages])
    bm25_na_idx = BM25([tokenize_no_accent(p['text']) for p in passages])

    dense_idx = None
    if not args.no_dense:
        from ragvi.dense import DEFAULT_MODEL, DenseIndex
        print('Nạp Dense (dùng cache nếu có)...')
        dense_idx = DenseIndex(DEFAULT_MODEL, passages, manifest)

    all_queries = read_jsonl(EVAL / 'queries.jsonl')
    qrels_map = defaultdict(dict)
    for r in read_jsonl(EVAL / 'qrels.jsonl'):
        qrels_map[r['query_id']][r['passage_id']] = r['relevance']

    out_dir = Path(args.out_dir)

    for split in ('dev', 'test'):
        queries = [q for q in all_queries
                   if q.get('status') != 'dropped'
                   and q.get('has_answer', True)
                   and q.get('split') == split]
        if not queries:
            print(f'Bỏ qua split={split} (không có câu hỏi)')
            continue

        print(f'\n{"─"*50}  split={split}  n={len(queries)}')
        config_results = []
        for cfg_name, cfg_desc, cfg_kwargs in CONFIGS:
            cfg_kwargs = dict(cfg_kwargs)          # không sửa CONFIGS (split sau vẫn cần rrf_k)
            rrf_k = cfg_kwargs.pop('rrf_k', 60)
            _, _, fn = make_hybrid(cfg_name, cfg_desc,
                                   bm25_idx, bm25_na_idx, dense_idx, pid_at,
                                   rrf_k=rrf_k, **cfg_kwargs)
            metrics = evaluate(fn, queries, qrels_map)
            config_results.append((cfg_name, cfg_desc, metrics))

        best = print_config_table(config_results, split)
        print_nodiac_detail(config_results)

        print('\nVẽ biểu đồ...')
        plot_config_comparison(config_results, out_dir, split)

    # ── In mô tả cấu hình ──
    print('\n── Mô tả cấu hình ──')
    for name, desc, _ in CONFIGS:
        print(f'  {name:14s}: {desc}')


if __name__ == '__main__':
    main()
