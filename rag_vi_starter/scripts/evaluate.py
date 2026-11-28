"""Đánh giá hiệu quả truy xuất: BM25, BM25-noaccent, Dense, Hybrid-RRF (Adaptive).

Chỉ số: Recall@5/10/20, MRR@10, NDCG@10 — tính theo graded relevance (0/1/2).

Dùng:
  python scripts/evaluate.py                        # test split, không dùng Dense
  python scripts/evaluate.py --split dev
  python scripts/evaluate.py --dense                # có Dense (nạp lâu ~17 phút lần đầu)
  python scripts/evaluate.py --dense --split all
"""
import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding='utf-8')

from ragvi.bm25 import BM25
from ragvi.corpus import EVAL, load_manifest, load_passages, read_jsonl
from ragvi.text import strip_accents, tokenize, tokenize_no_accent

# ── Tên hiển thị ──────────────────────────────────────────────────────────────
RETRIEVER_LABELS = {
    'bm25':       'BM25 (âm tiết)',
    'bm25_na':    'BM25-noaccent',
    'dense':      'Dense (e5-base)',
    'hybrid':     'Hybrid-RRF',
    'hybrid_opt': 'Hybrid-RRF (opt.)',
}
QUERY_TYPE_VI = {
    'verbatim':     'Nguyên văn',
    'paraphrase':   'Diễn đạt lại',
    'terminology':  'Thuật ngữ',
    'reference':    'Tham chiếu',
    'keyword':      'Từ khóa',
    'no_diacritics':'Không dấu',
}
DOMAIN_VI = {
    'education': 'Giáo dục',
    'general':   'Bách khoa',
    'it':        'CNTT',
    'law':       'Pháp luật',
}
K_VALUES = [5, 10, 20]
MRR_K = 10
NDCG_K = 10


# ── Chỉ số ────────────────────────────────────────────────────────────────────
def _dcg(gains, k):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def compute_metrics(ranked_pids, qrel, k_values=K_VALUES):
    """ranked_pids: list[str], qrel: {pid: rel}  → dict of metric values."""
    gains = [qrel.get(pid, 0) for pid in ranked_pids]
    ideal = sorted(qrel.values(), reverse=True)
    metrics = {}
    for k in k_values:
        metrics[f'recall@{k}'] = int(any(g > 0 for g in gains[:k]))
    # MRR@10
    mrr = 0.0
    for i, g in enumerate(gains[:MRR_K]):
        if g > 0:
            mrr = 1.0 / (i + 1)
            break
    metrics['mrr@10'] = mrr
    # NDCG@10
    dcg = _dcg(gains, NDCG_K)
    idcg = _dcg(ideal, NDCG_K)
    metrics['ndcg@10'] = dcg / idcg if idcg > 0 else 0.0
    return metrics


# ── Nhận diện query không dấu (tự động, không dùng nhãn) ─────────────────────
def _is_no_diacritics(text):
    return strip_accents(text).casefold() == text.casefold()


# ── Retriever wrappers (trả về list[passage_id]) ──────────────────────────────
def search_bm25(bm25_idx, pid_at, query_text, k):
    toks = tokenize(query_text)
    return [pid_at[i] for i, _ in bm25_idx.search(toks, k)]


def search_bm25_na(bm25_na_idx, pid_at, query_text, k):
    toks = tokenize_no_accent(query_text)
    return [pid_at[i] for i, _ in bm25_na_idx.search(toks, k)]


def search_dense(dense_idx, pid_at, query_text, k):
    return [pid_at[i] for i, _ in dense_idx.search(query_text, k)]


def search_hybrid(bm25_idx, bm25_na_idx, dense_idx, pid_at, query_text, k, rrf_k=60):
    """Baseline Adaptive: nếu không dấu → bỏ BM25 có dấu."""
    plain = _is_no_diacritics(query_text)
    pools = []
    if not plain:
        pools.append(bm25_idx.search(tokenize(query_text), k * 2))
    pools.append(bm25_na_idx.search(tokenize_no_accent(query_text), k * 2))
    if dense_idx:
        pools.append(dense_idx.search(query_text, k * 2))
    rrf_scores = {}
    for ranked in pools:
        for rank, (idx, _) in enumerate(ranked, 1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    top = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:k]
    return [pid_at[i] for i in top]


def search_hybrid_opt(bm25_idx, bm25_na_idx, dense_idx, pid_at, query_text, k, rrf_k=60):
    """Optimised Adaptive (config C_dense_boost từ tune_hybrid.py):
    - no_diacritics → BM25-noaccent only  (Dense mù với query không dấu)
    - câu thường    → BM25(w=1) + BM25na(w=0.5) + Dense(w=2)
    """
    plain = _is_no_diacritics(query_text)
    if plain:
        return [pid_at[i] for i, _ in bm25_na_idx.search(tokenize_no_accent(query_text), k)]

    pools_w = [
        (bm25_idx.search(tokenize(query_text), k * 2),          1.0),
        (bm25_na_idx.search(tokenize_no_accent(query_text), k * 2), 0.5),
    ]
    if dense_idx:
        pools_w.append((dense_idx.search(query_text, k * 2), 2.0))

    rrf_scores = {}
    for ranked, w in pools_w:
        for rank, (idx, _) in enumerate(ranked, 1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + w / (rrf_k + rank)
    top = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:k]
    return [pid_at[i] for i in top]


# ── Chạy đánh giá cho một retriever ──────────────────────────────────────────
def evaluate(retriever_fn, queries, qrels_map):
    """retriever_fn(query_text, k) → list[pid]; trả về list dict metric."""
    all_metrics = []
    for q in queries:
        qid = q['query_id']
        qrel = qrels_map.get(qid, {})
        ranked = retriever_fn(q['query'], max(K_VALUES))
        m = compute_metrics(ranked, qrel)
        m['query_id'] = qid
        m['query_type'] = q.get('query_type', '')
        m['domain'] = q.get('domain', '')
        all_metrics.append(m)
    return all_metrics


# ── Tổng hợp kết quả ──────────────────────────────────────────────────────────
def _mean(metrics, key):
    vals = [m[key] for m in metrics if key in m]
    return sum(vals) / len(vals) if vals else 0.0


def summarize(metrics):
    return {
        'recall@5':  _mean(metrics, 'recall@5'),
        'recall@10': _mean(metrics, 'recall@10'),
        'recall@20': _mean(metrics, 'recall@20'),
        'mrr@10':    _mean(metrics, 'mrr@10'),
        'ndcg@10':   _mean(metrics, 'ndcg@10'),
        'n':         len(metrics),
    }


# ── In bảng kết quả ───────────────────────────────────────────────────────────
COL = 18

def _hdr():
    h = f'{"Retriever":{COL}}{"R@5":>7}{"R@10":>7}{"R@20":>7}{"MRR@10":>8}{"NDCG@10":>9}{"N":>5}'
    return h + '\n' + '─' * len(h)


def _row(label, s):
    return (f'{label:{COL}}'
            f'{s["recall@5"]:7.3f}{s["recall@10"]:7.3f}{s["recall@20"]:7.3f}'
            f'{s["mrr@10"]:8.3f}{s["ndcg@10"]:9.3f}{s["n"]:5d}')


def print_table(results_map, title):
    print(f'\n{"="*65}')
    print(f'  {title}')
    print('='*65)
    print(_hdr())
    for name, metrics in results_map.items():
        print(_row(RETRIEVER_LABELS.get(name, name), summarize(metrics)))


def print_breakdown(results_map, group_key, label_map, title, metric='ndcg@10'):
    keys = sorted({m[group_key] for ms in results_map.values() for m in ms})
    retriever_names = list(results_map.keys())
    w = max(len(label_map.get(k, k)) for k in keys) + 2

    print(f'\n── {title} ({metric}) ─────────────────')
    header = f'{"":>{w}}' + ''.join(f'{RETRIEVER_LABELS[n]:>12}' for n in retriever_names)
    print(header)
    print('─' * len(header))
    for k in keys:
        row = f'{label_map.get(k, k):>{w}}'
        for name in retriever_names:
            subset = [m for m in results_map[name] if m[group_key] == k]
            row += f'{_mean(subset, metric):12.3f}' if subset else f'{"—":>12}'
        n = len([m for m in next(iter(results_map.values())) if m[group_key] == k])
        print(row + f'  (n={n})')


# ── Vẽ biểu đồ so sánh ───────────────────────────────────────────────────────
def plot_results(results_map, out_dir, split_label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({'font.family': 'DejaVu Sans',
                         'axes.spines.top': False, 'axes.spines.right': False})

    retriever_names = list(results_map.keys())
    labels = [RETRIEVER_LABELS[n] for n in retriever_names]
    colors = ['#4E79A7', '#F28E2B', '#59A14F', '#E15759', '#B07AA1'][:len(retriever_names)]

    # 1. Tổng quan: grouped bar cho 4 chỉ số chính
    metrics_to_plot = ['recall@10', 'mrr@10', 'ndcg@10']
    metric_labels = ['Recall@10', 'MRR@10', 'NDCG@10']

    n_ret = len(retriever_names)
    fig, ax = plt.subplots(figsize=(max(9, n_ret * 2), 4.5))
    x = np.arange(len(metrics_to_plot))
    width = max(0.10, 0.80 / n_ret)
    for i, (name, color) in enumerate(zip(retriever_names, colors)):
        s = summarize(results_map[name])
        vals = [s[m] for m in metrics_to_plot]
        offset = (i - n_ret / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=labels[i], color=color, zorder=2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Giá trị', fontsize=9)
    ax.set_title(f'So sánh Retriever — split={split_label}', fontsize=11, fontweight='bold')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc='upper left')
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'retriever_comparison_{split_label}.png'
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'  Lưu: {path}')

    # 2. NDCG@10 theo dạng câu hỏi (heatmap-like grouped bar)
    types_in_data = sorted({m['query_type'] for ms in results_map.values() for m in ms})
    if types_in_data:
        fig, ax = plt.subplots(figsize=(max(10, n_ret * 2), 4.5))
        x = np.arange(len(types_in_data))
        width = max(0.10, 0.80 / n_ret)
        for i, (name, color) in enumerate(zip(retriever_names, colors)):
            vals = []
            for t in types_in_data:
                subset = [m for m in results_map[name] if m['query_type'] == t]
                vals.append(_mean(subset, 'ndcg@10') if subset else 0)
            offset = (i - len(retriever_names)/2 + 0.5) * width
            ax.bar(x + offset, vals, width, label=labels[i], color=color, zorder=2, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([QUERY_TYPE_VI.get(t, t) for t in types_in_data],
                           rotation=20, ha='right', fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel('NDCG@10', fontsize=9)
        ax.set_title('NDCG@10 theo dạng câu hỏi', fontsize=11, fontweight='bold')
        ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8)
        path2 = out_dir / f'ndcg_by_type_{split_label}.png'
        fig.tight_layout()
        fig.savefig(path2, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f'  Lưu: {path2}')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', default='test', choices=['dev', 'test', 'all'],
                        help='Subset câu hỏi để đánh giá (mặc định: test)')
    parser.add_argument('--dense', action='store_true',
                        help='Bật Dense retriever (nạp model ~700MB, lần đầu encode ~17 phút)')
    parser.add_argument('--dense-model', default=None,
                        help='Mô hình dense, VD local:e5-vi-finetuned (mặc định: multilingual-e5-base)')
    parser.add_argument('--k', type=int, default=max(K_VALUES),
                        help='Số kết quả tối đa tìm cho mỗi retriever')
    parser.add_argument('--out-dir', default='docs/eval_results',
                        help='Thư mục lưu ảnh PNG')
    args = parser.parse_args()

    # ── nạp dữ liệu ──────────────────────────────────────────────────────────
    print('Nạp corpus...')
    passages = load_passages()
    manifest = load_manifest()
    pid_at = [p['passage_id'] for p in passages]  # idx → passage_id

    queries_all = read_jsonl(EVAL / 'queries.jsonl')
    if args.split == 'all':
        queries = [q for q in queries_all
                   if q.get('status') != 'dropped' and q.get('has_answer', True)]
    else:
        queries = [q for q in queries_all
                   if q.get('status') != 'dropped'
                   and q.get('has_answer', True)
                   and q.get('split') == args.split]

    if not queries:
        sys.exit(f'Không có câu hỏi trong split={args.split}. Chạy export_qrels.py trước.')

    qrels_map = defaultdict(dict)
    for r in read_jsonl(EVAL / 'qrels.jsonl'):
        qrels_map[r['query_id']][r['passage_id']] = r['relevance']

    print(f'Câu hỏi đánh giá: {len(queries)} (split={args.split})')

    # ── xây dựng index ───────────────────────────────────────────────────────
    print('Xây BM25...')
    bm25_idx = BM25([tokenize(p['text']) for p in passages])
    bm25_na_idx = BM25([tokenize_no_accent(p['text']) for p in passages])

    dense_idx = None
    if args.dense or args.dense_model:
        args.dense = True
        print('Nạp Dense model (có thể lâu)...')
        from ragvi.dense import DEFAULT_MODEL, DenseIndex
        dense_idx = DenseIndex(args.dense_model or DEFAULT_MODEL, passages, manifest)
        if args.dense_model:
            RETRIEVER_LABELS['dense'] = f'Dense ({args.dense_model.removeprefix("local:")})'

    # ── chạy retriever ───────────────────────────────────────────────────────
    K = max(K_VALUES)
    print('Đang đánh giá...')
    results_map = {}

    results_map['bm25'] = evaluate(
        lambda q, k: search_bm25(bm25_idx, pid_at, q, k),
        queries, qrels_map)

    results_map['bm25_na'] = evaluate(
        lambda q, k: search_bm25_na(bm25_na_idx, pid_at, q, k),
        queries, qrels_map)

    if args.dense:
        results_map['dense'] = evaluate(
            lambda q, k: search_dense(dense_idx, pid_at, q, k),
            queries, qrels_map)

    results_map['hybrid'] = evaluate(
        lambda q, k: search_hybrid(bm25_idx, bm25_na_idx, dense_idx, pid_at, q, k),
        queries, qrels_map)

    results_map['hybrid_opt'] = evaluate(
        lambda q, k: search_hybrid_opt(bm25_idx, bm25_na_idx, dense_idx, pid_at, q, k),
        queries, qrels_map)

    # ── in kết quả ───────────────────────────────────────────────────────────
    split_label = args.split
    print_table(results_map, f'KẾT QUẢ TỔNG QUAN — split={split_label}, n={len(queries)}')
    print_breakdown(results_map, 'query_type', QUERY_TYPE_VI,
                    'Theo dạng câu hỏi', metric='ndcg@10')
    print_breakdown(results_map, 'domain', DOMAIN_VI,
                    'Theo lĩnh vực', metric='ndcg@10')

    # ── thêm phân tích câu không dấu ─────────────────────────────────────────
    no_diac = [m for ms in results_map.values() for m in ms if m['query_type'] == 'no_diacritics']
    if no_diac:
        print('\n── Chú ý đặc biệt: câu không dấu ──')
        for name in results_map:
            subset = [m for m in results_map[name] if m['query_type'] == 'no_diacritics']
            if subset:
                print(f'  {RETRIEVER_LABELS[name]:18s}: NDCG@10={_mean(subset,"ndcg@10"):.3f}  Recall@10={_mean(subset,"recall@10"):.3f}')

    # ── lưu biểu đồ ──────────────────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    print('\nVẽ biểu đồ...')
    plot_results(results_map, out_dir, split_label)

    print('\nXong.')


if __name__ == '__main__':
    main()
