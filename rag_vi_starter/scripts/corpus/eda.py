"""Phân tích thăm dò dữ liệu (EDA) cho corpus và tập đánh giá RAG tiếng Việt.

Xuất:
  - Báo cáo thống kê in ra stdout
  - Biểu đồ PNG vào docs/eda/

Dùng: python scripts/corpus/eda.py [--out-dir docs/eda]
"""
import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

import matplotlib
matplotlib.use('Agg')  # không cần GUI
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from ragvi.corpus import EVAL, load_manifest, load_passages, read_jsonl
from ragvi.text import tokenize

# ── màu nhất quán theo domain ───────────────────────────────────────────────
DOMAIN_COLORS = {
    'education': '#4E79A7',
    'general':   '#F28E2B',
    'it':        '#59A14F',
    'law':       '#E15759',
}
DOMAIN_VI = {
    'education': 'Giáo dục',
    'general':   'Bách khoa',
    'it':        'CNTT',
    'law':       'Pháp luật',
}
QUERY_TYPE_VI = {
    'verbatim':     'Nguyên văn',
    'paraphrase':   'Diễn đạt lại',
    'terminology':  'Thuật ngữ',
    'reference':    'Tham chiếu',
    'keyword':      'Từ khóa',
    'no_diacritics':'Không dấu',
}
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
})


# ── helpers ──────────────────────────────────────────────────────────────────
def _bar(ax, labels, values, colors, title, xlabel='', ylabel='Số lượng'):
    bars = ax.bar(labels, values, color=colors, width=0.55, zorder=2)
    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                str(v), ha='center', va='bottom', fontsize=9, fontweight='bold')
    return bars


def _save(fig, out_dir, name):
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'  Lưu: {path}')


# ── 1. Corpus: passages per domain + length distribution ─────────────────────
def plot_corpus(passages, out_dir):
    domain_counts = Counter(p['domain'] for p in passages)
    lengths = [len(tokenize(p['text'])) for p in passages]
    domain_lengths = {d: [] for d in DOMAIN_COLORS}
    for p in passages:
        domain_lengths[p['domain']].append(len(tokenize(p['text'])))

    # 1a. Bar: số đoạn theo domain
    fig, ax = plt.subplots(figsize=(6, 4))
    domains = list(DOMAIN_COLORS)
    counts = [domain_counts[d] for d in domains]
    _bar(ax, [DOMAIN_VI[d] for d in domains], counts,
         [DOMAIN_COLORS[d] for d in domains],
         'Số đoạn văn theo lĩnh vực')
    _save(fig, out_dir, '01_passages_per_domain.png')

    # 1b. Histogram: phân phối độ dài đoạn văn (gộp + per domain)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.hist(lengths, bins=30, color='#4E79A7', edgecolor='white', zorder=2)
    ax.axvline(statistics.mean(lengths), color='#E15759', linestyle='--',
               linewidth=1.5, label=f'Trung bình {statistics.mean(lengths):.0f}')
    ax.axvline(statistics.median(lengths), color='#F28E2B', linestyle=':',
               linewidth=1.5, label=f'Trung vị {statistics.median(lengths):.0f}')
    ax.set_title('Phân phối độ dài đoạn văn', fontsize=11, fontweight='bold')
    ax.set_xlabel('Số âm tiết / đoạn', fontsize=9)
    ax.set_ylabel('Số đoạn', fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)

    ax = axes[1]
    for d in DOMAIN_COLORS:
        ax.hist(domain_lengths[d], bins=20, alpha=0.6,
                color=DOMAIN_COLORS[d], label=DOMAIN_VI[d], zorder=2)
    ax.set_title('Phân phối độ dài theo lĩnh vực', fontsize=11, fontweight='bold')
    ax.set_xlabel('Số âm tiết / đoạn', fontsize=9)
    ax.set_ylabel('Số đoạn', fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    _save(fig, out_dir, '02_passage_length_distribution.png')

    return domain_counts, lengths, domain_lengths


# ── 2. Vocab: Zipf distribution + top terms ──────────────────────────────────
def plot_vocab(passages, out_dir):
    all_tokens = []
    for p in passages:
        all_tokens.extend(tokenize(p['text']))
    vocab = Counter(all_tokens)

    # 2a. Zipf log-log
    freqs = sorted(vocab.values(), reverse=True)
    ranks = list(range(1, len(freqs)+1))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(ranks, freqs, '.', markersize=2, color='#4E79A7', alpha=0.6, zorder=2)
    ax.set_title('Phân phối tần suất âm tiết (Zipf)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Hạng (log)', fontsize=9)
    ax.set_ylabel('Tần suất (log)', fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    _save(fig, out_dir, '03_vocab_zipf.png')

    return vocab, all_tokens


# ── 3. Query: type distribution + độ dài ─────────────────────────────────────
def plot_queries(queries, out_dir):
    active = [q for q in queries if q.get('status') != 'dropped']
    type_counts = Counter(q['query_type'] for q in active)
    types = ['verbatim', 'paraphrase', 'terminology', 'reference', 'keyword', 'no_diacritics']
    type_colors = ['#4E79A7','#F28E2B','#59A14F','#E15759','#76B7B2','#B07AA1']

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # 3a. Bar theo dạng câu hỏi
    _bar(axes[0],
         [QUERY_TYPE_VI.get(t, t) for t in types],
         [type_counts.get(t, 0) for t in types],
         type_colors,
         'Câu hỏi theo dạng')
    axes[0].tick_params(axis='x', rotation=25)

    # 3b. Bar theo lĩnh vực
    domain_counts = Counter(q['domain'] for q in active)
    domains = list(DOMAIN_COLORS)
    _bar(axes[1],
         [DOMAIN_VI[d] for d in domains],
         [domain_counts.get(d, 0) for d in domains],
         [DOMAIN_COLORS[d] for d in domains],
         'Câu hỏi theo lĩnh vực')
    _save(fig, out_dir, '04_query_distribution.png')

    return active, type_counts


# ── 4. Term overlap (query vs seed passage) by query type ────────────────────
def plot_overlap(active_queries, passages, out_dir):
    by_id = {p['passage_id']: set(tokenize(p['text'])) for p in passages}
    types = ['verbatim', 'paraphrase', 'terminology', 'reference', 'keyword', 'no_diacritics']
    type_colors = ['#4E79A7','#F28E2B','#59A14F','#E15759','#76B7B2','#B07AA1']

    overlap_by_type = {t: [] for t in types}
    for q in active_queries:
        if not q.get('has_answer') or not q.get('source_passage_id'):
            continue
        seed = q['source_passage_id']
        if seed not in by_id:
            continue
        qtoks = set(tokenize(q['query']))
        ptoks = by_id[seed]
        ov = len(qtoks & ptoks) / max(len(qtoks), 1)
        overlap_by_type[q['query_type']].append(ov)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    data, labels, colors = [], [], []
    for t, c in zip(types, type_colors):
        if overlap_by_type[t]:
            data.append(overlap_by_type[t])
            labels.append(QUERY_TYPE_VI.get(t, t))
            colors.append(c)

    bp = ax.boxplot(data, patch_artist=True, medianprops={'color': 'black', 'linewidth': 2})
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=9)
    ax.set_ylabel('Tỉ lệ token câu hỏi có trong đoạn gốc', fontsize=9)
    ax.set_title('Độ phủ term giữa câu hỏi và đoạn văn gốc (theo dạng câu hỏi)',
                 fontsize=11, fontweight='bold')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    # Chú thích: verbatim cao nhất, no_diacritics thấp nhất
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=1, alpha=0.6)
    ax.text(len(data)+0.1, 0.5, '0.5', fontsize=7, va='center', color='gray')
    _save(fig, out_dir, '05_term_overlap_by_type.png')

    return overlap_by_type


# ── In báo cáo text ───────────────────────────────────────────────────────────
def print_report(passages, vocab, all_tokens, active_queries, overlap_by_type, domain_counts, lengths):
    print('\n' + '='*60)
    print('  BÁO CÁO EDA — RAG TIẾNG VIỆT ĐA LĨNH VỰC')
    print('='*60)

    print('\n[1] CORPUS')
    print(f'  Tổng số đoạn văn  : {len(passages):,}')
    for d in DOMAIN_COLORS:
        print(f'    {DOMAIN_VI[d]:12s}: {domain_counts[d]:4d} đoạn')
    print(f'  Độ dài (âm tiết/đoạn):')
    print(f'    Nhỏ nhất  : {min(lengths)}')
    print(f'    Lớn nhất  : {max(lengths)}')
    print(f'    Trung bình: {statistics.mean(lengths):.1f}')
    print(f'    Trung vị  : {statistics.median(lengths):.1f}')
    print(f'    P10 / P90 : {sorted(lengths)[len(lengths)//10]} / {sorted(lengths)[9*len(lengths)//10]}')

    print(f'\n[2] TỪ VỰNG')
    print(f'  Kho từ vựng (âm tiết): {len(vocab):,}')
    print(f'  Tổng số token         : {len(all_tokens):,}')
    hapax = sum(1 for c in vocab.values() if c == 1)
    print(f'  Âm tiết chỉ xuất hiện 1 lần (hapax): {hapax} ({100*hapax/len(vocab):.1f}%)')
    top = vocab.most_common(15)
    print(f'  Top 15 âm tiết: {[t for t, _ in top]}')

    print(f'\n[3] CÂU HỎI')
    print(f'  Tổng (active): {len(active_queries)}')
    domain_q = Counter(q['domain'] for q in active_queries)
    for d in DOMAIN_COLORS:
        print(f'    {DOMAIN_VI[d]:12s}: {domain_q.get(d,0):3d}')
    type_q = Counter(q['query_type'] for q in active_queries)
    print(f'  Theo dạng:')
    for t, vi in QUERY_TYPE_VI.items():
        print(f'    {vi:16s}: {type_q.get(t,0):3d}')
    qlens = [len(tokenize(q['query'])) for q in active_queries]
    print(f'  Độ dài câu hỏi: min={min(qlens)} max={max(qlens)} mean={statistics.mean(qlens):.1f}')
    has_ans = sum(1 for q in active_queries if q.get('has_answer', True))
    print(f'  Có đáp án trong corpus: {has_ans} | Không có: {len(active_queries)-has_ans}')

    print(f'\n[4] ĐỘ PHỦ TERM (query vs seed passage)')
    for t, vi in QUERY_TYPE_VI.items():
        vals = overlap_by_type.get(t, [])
        if vals:
            print(f'  {vi:16s}: mean={statistics.mean(vals):.2f}  '
                  f'median={statistics.median(vals):.2f}  n={len(vals)}')

    print('\n  → Dạng "Nguyên văn" có overlap cao nhất → BM25 phải hoạt động tốt.')
    print('  → Dạng "Diễn đạt lại" và "Không dấu" overlap thấp hơn')
    print('     → cần Dense/Hybrid để bù đắp.\n')


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default='docs/eda', help='Thư mục lưu ảnh PNG')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Đang nạp dữ liệu...')
    passages = load_passages()
    queries = read_jsonl(EVAL / 'queries.jsonl')

    print('Vẽ biểu đồ...')
    domain_counts, lengths, _ = plot_corpus(passages, out_dir)
    vocab, all_tokens = plot_vocab(passages, out_dir)
    active_queries, _ = plot_queries(queries, out_dir)
    overlap_by_type = plot_overlap(active_queries, passages, out_dir)

    print_report(passages, vocab, all_tokens, active_queries,
                 overlap_by_type, domain_counts, lengths)

    print(f'Biểu đồ đã lưu tại: {out_dir.resolve()}')


if __name__ == '__main__':
    main()
