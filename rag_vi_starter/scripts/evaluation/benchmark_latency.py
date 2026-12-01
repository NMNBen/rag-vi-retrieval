"""Đo chi phí của các retriever: độ trễ truy vấn, bộ nhớ (RAM) và chi phí xây chỉ mục.

Đo trên CPU, mỗi truy vấn chạy tuần tự (batch = 1) như khi người dùng hỏi trong demo.
Làm nóng (warm-up) vài câu, rồi với mỗi câu hỏi của split chạy mọi retriever xen kẽ theo
thứ tự ngẫu nhiên (để dao động xung nhịp CPU không thiên vị retriever nào); báo cáo trung bình, p50, p95, p99, lớn nhất và số truy vấn/giây. Đồng thời tính lại
NDCG@10/MRR@10/Recall@10 từ chính kết quả đã đo để có bảng đánh đổi chất lượng – chi phí.

RAM đo bằng RSS của tiến trình sau từng bước nạp (dữ liệu → BM25 → mô hình dense →
ma trận embedding), cộng với đỉnh bộ nhớ (peak working set trên Windows).

Dùng:
  python scripts/evaluation/benchmark_latency.py
  python scripts/evaluation/benchmark_latency.py --model intfloat/multilingual-e5-base --threads 4
"""
import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from evaluate import (compute_metrics, search_bm25, search_bm25_na, search_hybrid,
                      search_hybrid_opt)
from ragvi.bm25 import BM25
from ragvi.corpus import EVAL, INDEXES, ROOT, load_manifest, load_passages, read_jsonl
from ragvi.text import tokenize, tokenize_no_accent

PROC = psutil.Process()
K = 20


def rss_mb():
    return PROC.memory_info().rss / 2**20


def peak_mb():
    info = PROC.memory_info()
    peak = getattr(info, 'peak_wset', None)   # chỉ có trên Windows
    return peak / 2**20 if peak else None


class TimedDense:
    """Giống DenseIndex.search nhưng tách thời gian mã hóa câu hỏi và thời gian tìm trên ma trận."""

    def __init__(self, idx):
        self.idx = idx
        self.encode_ms, self.search_ms = [], []
        self.record = False

    def search(self, query, k):
        t0 = time.perf_counter()
        q = self.idx.model.encode([self.idx.q_prefix + query], normalize_embeddings=True,
                                  convert_to_numpy=True)[0]
        t1 = time.perf_counter()
        scores = self.idx.emb @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]
        t2 = time.perf_counter()
        if self.record:
            self.encode_ms.append((t1 - t0) * 1000)
            self.search_ms.append((t2 - t1) * 1000)
        return [(int(i), float(scores[i])) for i in top]


def latency_stats(ms):
    a = np.asarray(ms)
    return {'mean': a.mean(), 'p50': np.percentile(a, 50), 'p95': np.percentile(a, 95),
            'p99': np.percentile(a, 99), 'max': a.max(), 'qps': 1000 / a.mean()}


def run_interleaved(retrievers, dense, queries, qrels_map, warmup, seed):
    """Với mỗi câu hỏi chạy mọi retriever theo thứ tự ngẫu nhiên, để dao động của CPU
    (tăng/giảm xung theo nhiệt độ, tiến trình nền) chia đều cho các retriever."""
    rng = np.random.default_rng(seed)
    for q in queries[:warmup]:
        for _, _, fn in retrievers:
            fn(q['query'], K)
    times = {key: [] for key, _, _ in retrievers}
    metrics = {key: [] for key, _, _ in retrievers}
    for q in queries:
        for j in rng.permutation(len(retrievers)):
            key, _, fn = retrievers[j]
            dense.record = key == 'dense'
            t0 = time.perf_counter()
            ranked = fn(q['query'], K)
            times[key].append((time.perf_counter() - t0) * 1000)
            dense.record = False
            metrics[key].append(compute_metrics(ranked, qrels_map.get(q['query_id'], {})))
    quality = {key: {m: float(np.mean([x[m] for x in ms])) for m in ('ndcg@10', 'mrr@10', 'recall@10')}
               for key, ms in metrics.items()}
    return times, quality


def plot_tradeoff(rows, path):
    """Biểu đồ đánh đổi: độ trễ trung bình (log) – NDCG@10. Một chuỗi, nhãn trực tiếp."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    surface, text1, text2, grid, series = '#ffffff', '#191919', '#666666', '#e5e5e5', '#257de0'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor=surface)
    ax.set_facecolor(surface)
    xs = [r['latency']['mean'] for r in rows]
    ys = [r['quality']['ndcg@10'] for r in rows]
    ax.scatter(xs, ys, s=64, color=series, edgecolors=surface, linewidths=2, zorder=3)
    # Vị trí nhãn riêng cho từng điểm để không đè nhau (các điểm BM25 và Dense/Hybrid nằm sát nhau)
    placement = {'bm25': ((-10, 6), 'right', 'bottom'), 'bm25_na': ((10, -6), 'left', 'top'),
                 'dense': ((-10, -2), 'right', 'top'), 'hybrid': ((10, -2), 'left', 'top'),
                 'hybrid_opt': ((10, 2), 'left', 'bottom')}
    for r, x, y in zip(rows, xs, ys):
        offset, ha, va = placement.get(r['key'], ((8, -4), 'left', 'top'))
        ax.annotate(f"{r['label']}\n{x:.1f} ms · {y:.3f}", (x, y), xytext=offset, ha=ha, va=va,
                    textcoords='offset points', fontsize=8, color=text1)
    ax.set_xscale('log')
    ax.set_xlim(min(xs) / 2.5, max(xs) * 3.2)
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100, 200]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(min(ys) - 0.03, max(ys) + 0.03)
    ax.set_xlabel('Độ trễ trung bình mỗi truy vấn (ms, thang log)', color=text2)
    ax.set_ylabel('NDCG@10 (split test)', color=text2)
    ax.set_title('Đánh đổi chất lượng – độ trễ của các retriever (CPU)', color=text1,
                 fontsize=11, fontweight='bold', loc='left')
    ax.grid(True, color=grid, linewidth=1, linestyle='-')
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=text2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default='local:e5-vi-finetuned-v2', help='Mô hình dense')
    parser.add_argument('--split', default='test', choices=['dev', 'test', 'all'])
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--threads', type=int, default=None, help='Số luồng torch (mặc định: của torch)')
    parser.add_argument('--seed', type=int, default=42, help='Seed cho thứ tự chạy xen kẽ')
    parser.add_argument('--out-dir', default='docs/eval_results/latency')
    args = parser.parse_args()

    mem = [('Python + thư viện cơ bản', rss_mb(), None)]

    # ── dữ liệu ──────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    passages = load_passages()
    manifest = load_manifest()
    pid_at = [p['passage_id'] for p in passages]
    queries = [q for q in read_jsonl(EVAL / 'queries.jsonl')
               if q.get('status') != 'dropped' and q.get('has_answer', True)
               and (args.split == 'all' or q.get('split') == args.split)]
    qrels_map = defaultdict(dict)
    for r in read_jsonl(EVAL / 'qrels.jsonl'):
        qrels_map[r['query_id']][r['passage_id']] = r['relevance']
    mem.append(('+ nạp corpus và câu hỏi', rss_mb(), time.perf_counter() - t0))

    # ── chỉ mục BM25 ─────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    bm25_idx = BM25([tokenize(p['text']) for p in passages])
    t_bm25 = time.perf_counter() - t0
    t0 = time.perf_counter()
    bm25_na_idx = BM25([tokenize_no_accent(p['text']) for p in passages])
    t_bm25_na = time.perf_counter() - t0
    mem.append(('+ 2 chỉ mục BM25 (có dấu, không dấu)', rss_mb(), t_bm25 + t_bm25_na))

    # ── dense ────────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    from ragvi.dense import DenseIndex, _slug
    dense_idx = DenseIndex(args.model, passages, manifest)
    t_dense_load = time.perf_counter() - t0
    mem.append(('+ mô hình dense + ma trận embedding', rss_mb(), t_dense_load))
    emb_mb = dense_idx.emb.nbytes / 2**20
    # Thời gian mã hóa corpus ghi lúc tạo từng cache (mọi mô hình cùng kiến trúc e5-base)
    encode_seconds = {}
    for meta_path in sorted(INDEXES.glob(f'dense_*_{manifest["passages_sha256"][:12]}.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('encode_seconds'):
            encode_seconds[meta['model']] = meta['encode_seconds']
    dense = TimedDense(dense_idx)

    # ── đo độ trễ ────────────────────────────────────────────────────────────
    retrievers = [
        ('bm25', 'BM25 (âm tiết)', lambda q, k: search_bm25(bm25_idx, pid_at, q, k)),
        ('bm25_na', 'BM25-noaccent', lambda q, k: search_bm25_na(bm25_na_idx, pid_at, q, k)),
        ('dense', 'Dense', lambda q, k: dense_pids(q, k)),
        ('hybrid', 'Hybrid-RRF', lambda q, k: search_hybrid(bm25_idx, bm25_na_idx, dense, pid_at, q, k)),
        ('hybrid_opt', 'Hybrid-RRF (opt.)',
         lambda q, k: search_hybrid_opt(bm25_idx, bm25_na_idx, dense, pid_at, q, k)),
    ]

    def dense_pids(q, k):
        return [pid_at[i] for i, _ in dense.search(q, k)]

    print(f'Đo {len(retrievers)} retriever xen kẽ trên {len(queries)} câu hỏi...')
    times, quality = run_interleaved(retrievers, dense, queries, qrels_map, args.warmup, args.seed)
    rows = [{'key': key, 'label': label, 'latency': latency_stats(times[key]), 'quality': quality[key]}
            for key, label, _ in retrievers]
    mem.append(('Sau khi chạy toàn bộ truy vấn', rss_mb(), None))
    dense_parts = {'Mã hóa câu hỏi (mô hình)': latency_stats(dense.encode_ms),
                   'Tích vô hướng + chọn top-k (numpy)': latency_stats(dense.search_ms)}

    # ── báo cáo ──────────────────────────────────────────────────────────────
    vm = psutil.virtual_memory()
    env = {
        'cpu': platform.processor(), 'physical_cores': psutil.cpu_count(logical=False),
        'logical_cores': psutil.cpu_count(), 'ram_gb': round(vm.total / 2**30, 1),
        'os': platform.platform(), 'python': platform.python_version(),
        'torch': torch.__version__, 'torch_threads': torch.get_num_threads(),
        'model': args.model, 'split': args.split, 'n_queries': len(queries),
        'n_passages': len(passages), 'warmup': args.warmup,
        'created_at': datetime.now(timezone.utc).isoformat(),
    }
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    L = [
        '# Đo chi phí truy xuất: độ trễ, bộ nhớ, xây chỉ mục',
        '',
        f"- Máy: {env['cpu']}, {env['physical_cores']} nhân / {env['logical_cores']} luồng, "
        f"RAM {env['ram_gb']} GB, chỉ CPU; {env['os']}",
        f"- Python {env['python']}, torch {env['torch']} ({env['torch_threads']} luồng)",
        f"- Mô hình dense: `{args.model}`; {len(passages)} passage; "
        f"{len(queries)} câu hỏi split={args.split}, mỗi câu chạy tuần tự (batch = 1), "
        f"làm nóng {args.warmup} câu trước khi đo; lấy top-{K}; với mỗi câu, các retriever chạy "
        f"xen kẽ theo thứ tự ngẫu nhiên (seed={args.seed})",
        '- Độ trễ tính từ lúc nhận chuỗi câu hỏi tới khi có danh sách passage_id '
        '(gồm tách từ, mã hóa câu hỏi, chấm điểm, gộp RRF)',
        '',
        '## Độ trễ truy vấn và chất lượng',
        '',
        '| Retriever | TB (ms) | p50 | p95 | p99 | Max | Truy vấn/giây | NDCG@10 | MRR@10 | Recall@10 |',
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    for r in rows:
        s, qy = r['latency'], r['quality']
        L.append(f"| {r['label']} | {s['mean']:.1f} | {s['p50']:.1f} | {s['p95']:.1f} | {s['p99']:.1f} | "
                 f"{s['max']:.1f} | {s['qps']:.0f} | {qy['ndcg@10']:.3f} | {qy['mrr@10']:.3f} | "
                 f"{qy['recall@10']:.3f} |")
    L += ['', '### Phân rã độ trễ của Dense', '',
          '| Thành phần | TB (ms) | p50 | p95 |', '|---|---|---|---|']
    for name, s in dense_parts.items():
        L.append(f"| {name} | {s['mean']:.2f} | {s['p50']:.2f} | {s['p95']:.2f} |")
    L += ['', '## Bộ nhớ (RSS của tiến trình)', '',
          '| Bước | RSS sau bước (MB) | Tăng thêm (MB) | Thời gian (s) |', '|---|---|---|---|']
    prev = None
    for name, val, secs in mem:
        delta = '' if prev is None else f'{val - prev:+.0f}'
        L.append(f"| {name} | {val:.0f} | {delta} | {'' if secs is None else f'{secs:.1f}'} |")
        prev = val
    peak = peak_mb()
    if peak:
        L.append(f'\nĐỉnh bộ nhớ (peak working set): **{peak:.0f} MB**. '
                 f'Riêng ma trận embedding {dense_idx.emb.shape}: {emb_mb:.1f} MB (float32).')
    L += ['', '## Chi phí xây chỉ mục (một lần, offline)', '',
          '| Chỉ mục | Thời gian |', '|---|---|',
          f'| BM25 âm tiết | {t_bm25:.1f} s |',
          f'| BM25 không dấu | {t_bm25_na:.1f} s |']
    for model_name, secs in encode_seconds.items():
        L.append(f'| Embedding dense {len(passages)} passage bằng `{model_name}` (CPU, lúc tạo cache) | '
                 f'{secs:.0f} s (~{secs / 60:.0f} phút) |')
    L.append(f'| Nạp mô hình dense + cache embedding (mỗi lần khởi động) | {t_dense_load:.1f} s |')
    if len(encode_seconds) > 1:
        L.append('\nCác mô hình dense cùng kiến trúc e5-base nên chi phí mã hóa như nhau về lý thuyết; '
                 'chênh lệch giữa các lần do tải của máy lúc chạy.')
    L += ['', '![Đánh đổi chất lượng – độ trễ](latency_tradeoff.png)', '']

    report = '\n'.join(L)
    (out / 'latency_benchmark.md').write_text(report, encoding='utf-8')
    (out / 'latency_results.json').write_text(json.dumps({
        'env': env, 'retrievers': rows, 'dense_breakdown': dense_parts,
        'memory_mb': [{'step': n, 'rss': v, 'seconds': s} for n, v, s in mem], 'peak_mb': peak,
        'embedding_mb': emb_mb, 'index_build_seconds': {'bm25': t_bm25, 'bm25_noaccent': t_bm25_na,
                                                        'dense_encode_cached': encode_seconds,
                                                        'dense_load': t_dense_load},
    }, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    plot_tradeoff(rows, out / 'latency_tradeoff.png')
    print('\n' + report)
    print(f'Đã lưu: {out}')


if __name__ == '__main__':
    main()
