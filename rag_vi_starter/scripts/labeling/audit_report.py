"""Phân tích mẫu kiểm tra nhãn: nhãn tự động (A1) so với người chấm thứ hai (mặc định A2).

Đầu vào: data/eval/audit_sample.json (make_audit_sample.py) + judgments.jsonl.
Chỉ dùng những câu hỏi đã được A2 chấm đủ mọi ứng viên (cho phép chạy khi đang chấm dở).
Với ứng viên không có nhãn A1 (ngoài pool), nhãn A1 ngầm định = 0, đúng quy tắc tự động
(chỉ passage gốc = 2 và passage kề = 1).

Báo cáo (docs/eval_results/audit/audit_report.md):
  1. Độ đồng thuận A1–A2: tỉ lệ khớp, Cohen's kappa (3 mức và liên quan/không), ma trận nhầm lẫn
  2. Phân loại bất đồng: passage gốc bị A2 chấm 0, passage kề không liên quan, passage liên quan bị bỏ sót
  3. Xếp hạng các retriever theo nhãn A1 và theo nhãn A2 trên cùng mẫu (@5, vì ứng viên = hợp top-5)
  4. Ca điển hình cho phân tích lỗi (Adaptive Hybrid): thành công, thất bại thật, thiếu nhãn

Dùng:
  python scripts/labeling/audit_report.py
  python scripts/labeling/audit_report.py --annotator A2 --judgments data/eval/judgments.jsonl
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from export_qrels import cohen_kappa
from ragvi.corpus import EVAL, ROOT, load_passages, read_jsonl

LABELS = {'bm25': 'BM25 (âm tiết)', 'bm25_na': 'BM25-noaccent', 'dense': 'Dense (e5 v2)',
          'hybrid': 'Hybrid-RRF', 'hybrid_opt': 'Adaptive Hybrid'}
DOMAIN_VI = {'education': 'Giáo dục', 'general': 'Bách khoa', 'it': 'CNTT', 'law': 'Pháp luật'}
TYPE_VI = {'verbatim': 'Nguyên văn', 'paraphrase': 'Diễn đạt lại', 'terminology': 'Thuật ngữ',
           'reference': 'Tham chiếu', 'keyword': 'Từ khóa', 'no_diacritics': 'Không dấu'}
K = 5


def ndcg(ranked, qrel, k=K):
    dcg = sum(qrel.get(p, 0) / math.log2(i + 2) for i, p in enumerate(ranked[:k]))
    ideal = sorted(qrel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr(ranked, qrel, k=K):
    return next((1 / (i + 1) for i, p in enumerate(ranked[:k]) if qrel.get(p, 0) > 0), 0.0)


def hit(ranked, qrel, k=K):
    return float(any(qrel.get(p, 0) > 0 for p in ranked[:k]))


def bootstrap_ci(d, rng, n_iter=10000):
    d = np.asarray(d, dtype=float)
    means = d[rng.integers(0, len(d), size=(n_iter, len(d)))].mean(axis=1)
    return np.quantile(means, 0.025), np.quantile(means, 0.975)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--annotator', default='A2')
    parser.add_argument('--audit', default=str(EVAL / 'audit_sample.json'))
    parser.add_argument('--judgments', default=str(EVAL / 'judgments.jsonl'))
    parser.add_argument('--out', default='docs/eval_results/audit/audit_report.md')
    parser.add_argument('--max-cases', type=int, default=4, help='Số ca tối đa mỗi nhóm phân tích lỗi')
    args = parser.parse_args()

    audit = json.loads(Path(args.audit).read_text(encoding='utf-8'))
    queries = {q['query_id']: q for q in read_jsonl(EVAL / 'queries.jsonl')}
    by_id = {p['passage_id']: p for p in load_passages()}

    latest = {}
    for j in read_jsonl(args.judgments):
        if j['annotator'] == args.annotator:
            latest[(j['query_id'], j['passage_id'])] = j
    a2 = defaultdict(dict)
    notes = {}
    for (qid, pid), j in latest.items():
        a2[qid][pid] = j['relevance']
        if j.get('note'):
            notes[qid, pid] = j['note']

    items = audit['queries']
    done = [it for it in items if all(pid in a2[it['query_id']] for pid in it['candidates'])]
    n_pairs_done = sum(len(it['candidates']) for it in done)
    n_judged = sum(1 for it in items for pid in it['candidates'] if pid in a2[it['query_id']])
    print(f'{args.annotator}: đã chấm {n_judged}/{audit["n_pairs"]} cặp; '
          f'{len(done)}/{len(items)} câu hỏi chấm đủ (chỉ phân tích các câu này)')
    if not done:
        sys.exit('Chưa có câu hỏi nào được chấm đủ.')

    # ── 1. đồng thuận ────────────────────────────────────────────────────────
    pairs, rows = [], []
    for it in done:
        qid = it['query_id']
        for pid in it['candidates']:
            a, b = it['provenance'][pid]['a1'], a2[qid][pid]
            pairs.append((a, b))
            rows.append((it, pid, a, b))
    n = len(pairs)
    agree = sum(a == b for a, b in pairs) / n
    agree_bin = sum((a > 0) == (b > 0) for a, b in pairs) / n
    k3 = cohen_kappa(pairs)
    k2 = cohen_kappa([(a > 0, b > 0) for a, b in pairs])
    conf = Counter(pairs)

    # ── 2. phân loại bất đồng ────────────────────────────────────────────────
    seed_rejected = [r for r in rows if r[2] == 2 and r[3] == 0]
    seed_partial = [r for r in rows if r[2] == 2 and r[3] == 1]
    neighbor_irrelevant = [r for r in rows if r[2] == 1 and r[3] == 0]
    neighbor_total = sum(1 for r in rows if r[2] == 1)
    missed = [r for r in rows if r[2] == 0 and r[3] > 0]
    missed_full = [r for r in missed if r[3] == 2]
    missed_by = Counter(name for it, pid, _, _ in missed for name in it['provenance'][pid]['ranks'])
    q_with_missed = len({r[0]['query_id'] for r in missed})

    # ── 3. xếp hạng retriever theo hai bộ nhãn (@5) ──────────────────────────
    def run_list(it, name):
        ranks = {pid: v['ranks'][name] for pid, v in it['provenance'].items() if name in v['ranks']}
        return sorted(ranks, key=ranks.get)

    metric_rows, per_q = [], defaultdict(dict)
    for name in audit['retrievers']:
        vals = {'A1': defaultdict(list), args.annotator: defaultdict(list)}
        for it in done:
            ranked = run_list(it, name)
            q_a1 = {pid: v['a1'] for pid, v in it['provenance'].items() if v['a1'] > 0}
            q_a2 = {pid: r for pid, r in a2[it['query_id']].items() if r > 0 and pid in it['provenance']}
            for tag, qrel in (('A1', q_a1), (args.annotator, q_a2)):
                vals[tag]['ndcg'].append(ndcg(ranked, qrel))
                vals[tag]['mrr'].append(mrr(ranked, qrel))
                vals[tag]['hit'].append(hit(ranked, qrel))
            per_q[name][it['query_id']] = vals[args.annotator]['ndcg'][-1]
        metric_rows.append((name, {t: {m: float(np.mean(v)) for m, v in d.items()} for t, d in vals.items()}))

    rng = np.random.default_rng(42)
    qids = [it['query_id'] for it in done]
    diffs = []
    for other in ('bm25', 'dense', 'hybrid'):
        d = [per_q['hybrid_opt'][q] - per_q[other][q] for q in qids]
        lo, hi = bootstrap_ci(d, rng)
        diffs.append((other, float(np.mean(d)), lo, hi))

    # ── 4. ca điển hình (Adaptive Hybrid, nhãn A2) ───────────────────────────
    def describe(it, show_runs=('bm25', 'dense', 'hybrid_opt')):
        q = queries[it['query_id']]
        qa2 = a2[it['query_id']]
        out = [f"**{it['query_id']}** ({DOMAIN_VI.get(it['domain'])}, {TYPE_VI.get(it['query_type'])}): "
               f"_{q['query']}_", '']
        for name in show_runs:
            ranked = run_list(it, name)
            marks = []
            for pid in ranked:
                p = by_id[pid]
                head = p['title'] + (f" — {p['section'][:70]}" if p.get('section') else '')
                tag = {2: '✓✓', 1: '✓'}.get(qa2.get(pid, 0), '✗')
                a1tag = {2: 'gốc', 1: 'kề'}.get(it['provenance'][pid]['a1'], '')
                marks.append(f"{tag} {head}" + (f' [A1: {a1tag}]' if a1tag else ''))
            out.append(f"- {LABELS[name]}: " + '; '.join(f'({i}) {m}' for i, m in enumerate(marks, 1)))
        for pid in it['candidates']:
            if (it['query_id'], pid) in notes:
                out.append(f"- Ghi chú của {args.annotator} ({by_id[pid]['title']}): {notes[it['query_id'], pid]}")
        return '\n'.join(out) + '\n'

    def first_rel(it, name):
        ranked = run_list(it, name)
        return next((i + 1 for i, p in enumerate(ranked) if a2[it['query_id']].get(p, 0) > 0), None)

    wins = [it for it in done if first_rel(it, 'hybrid_opt') == 1
            and (first_rel(it, 'bm25') is None or first_rel(it, 'dense') is None)]
    failures = [it for it in done if first_rel(it, 'hybrid_opt') is None]
    label_gaps = [it for it in done if any(pid for pid in run_list(it, 'hybrid_opt')
                                           if a2[it['query_id']].get(pid, 0) > 0
                                           and it['provenance'][pid]['a1'] == 0)]

    # ── báo cáo ──────────────────────────────────────────────────────────────
    A = args.annotator
    is_llm = A.upper().startswith('LLM')
    who = ('mô hình ngôn ngữ lớn (Claude, LLM-as-a-judge) — KHÔNG phải người chấm' if is_llm
           else 'người chấm thứ hai')
    L = [f'# Kiểm tra nhãn: A1 (tự động) so với {A} ({"LLM" if is_llm else "người"})', '',
         f'- {A} = {who}; chấm theo cùng tiêu chí 0/1/2 trong docs/annotation_guide.md',
         f"- Mẫu: {len(done)}/{len(items)} câu test đã chấm đủ ({n_pairs_done} cặp); "
         f"chọn ngẫu nhiên {audit['per_domain']} câu/lĩnh vực, seed={audit['seed']}",
         f"- Ứng viên mỗi câu = hợp top-{audit['top_k']} của 5 retriever ∪ passage có nhãn A1 > 0; "
         f'{A} chấm mù (không thấy nhãn A1, passage gốc, hay hệ thống nào trả về)',
         '- A1: passage gốc = 2, passage kề (±1) = 1, còn lại = 0 (ứng viên ngoài pool A1 coi là 0)', '',
         '## 1. Độ đồng thuận', '',
         '| Chỉ số | Giá trị |', '|---|---|',
         f'| Số cặp | {n} |',
         f'| Khớp hoàn toàn (0/1/2) | {agree:.1%} |',
         f'| Khớp liên quan / không liên quan | {agree_bin:.1%} |',
         f"| Cohen's kappa 3 mức | {k3:.2f} |",
         f"| Cohen's kappa liên quan/không | {k2:.2f} |", '',
         f'Ma trận nhầm lẫn (hàng: A1, cột: {A}):', '',
         f'| A1 \\ {A} | 0 | 1 | 2 |', '|---|---|---|---|']
    for a in (0, 1, 2):
        L.append(f'| **{a}** | ' + ' | '.join(str(conf.get((a, b), 0)) for b in (0, 1, 2)) + ' |')
    L += ['', '## 2. Phân loại bất đồng', '',
          f'- Passage gốc bị {A} chấm 0 (câu hỏi lệch đề / passage không trả lời được): **{len(seed_rejected)}**'
          f' / {sum(1 for r in rows if r[2] == 2)}; chấm 1 (chỉ trả lời một phần): {len(seed_partial)}',
          f'- Passage kề bị {A} chấm 0 (nhãn "kề = 1" quá rộng): **{len(neighbor_irrelevant)}** / {neighbor_total}',
          f'- Passage liên quan bị nhãn A1 bỏ sót (A1 = 0, {A} > 0): **{len(missed)}** cặp '
          f'({len(missed_full)} trong số đó {A} chấm 2), ở {q_with_missed}/{len(done)} câu hỏi',
          '- Passage bị bỏ sót do retriever nào đưa vào top-5: '
          + ', '.join(f'{LABELS[k]} {v}' for k, v in missed_by.most_common()), '',
          f'## 3. Các retriever theo nhãn A1 và nhãn {A} (cùng {len(done)} câu, @{K})', '',
          f'| Retriever | NDCG@5 (A1) | NDCG@5 ({A}) | MRR@5 (A1) | MRR@5 ({A}) | Recall@5 (A1) | Recall@5 ({A}) |',
          '|---|---|---|---|---|---|---|']
    for name, v in metric_rows:
        L.append(f"| {LABELS[name]} | {v['A1']['ndcg']:.3f} | {v[A]['ndcg']:.3f} | {v['A1']['mrr']:.3f} | "
                 f"{v[A]['mrr']:.3f} | {v['A1']['hit']:.3f} | {v[A]['hit']:.3f} |")
    order_a1 = [LABELS[n] for n, v in sorted(metric_rows, key=lambda x: -x[1]['A1']['ndcg'])]
    order_a2 = [LABELS[n] for n, v in sorted(metric_rows, key=lambda x: -x[1][A]['ndcg'])]
    L += ['', f'Thứ tự theo NDCG@5 — A1: {" > ".join(order_a1)}', '',
          f'Thứ tự theo NDCG@5 — {A}: {" > ".join(order_a2)}', '',
          f'Hiệu NDCG@5 theo nhãn {A} (Adaptive Hybrid − phương pháp khác), KTC 95% bootstrap:', '']
    for other, m, lo, hi in diffs:
        L.append(f'- so với {LABELS[other]}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]')
    L += ['', f'Lưu ý: mẫu nhỏ ({len(done)} câu) nên khoảng tin cậy rộng; kết quả chính vẫn là tập test 696 câu '
          'với nhãn A1, phần này dùng để ước lượng độ tin cậy của nhãn A1.', '',
          f'## 4. Ca điển hình cho phân tích lỗi (Adaptive Hybrid, nhãn {A})', '',
          f'Ký hiệu: ✓✓ = {A} chấm 2, ✓ = {A} chấm 1, ✗ = {A} chấm 0; [A1: gốc/kề] = nhãn tự động.', '',
          f'### 4.1 Thành công: Adaptive Hybrid đúng ở hạng 1 trong khi BM25 hoặc Dense trượt top-5 ({len(wins)} câu)', '']
    L += [describe(it) for it in wins[:args.max_cases]]
    L += [f'### 4.2 Thất bại: không có passage liên quan nào trong top-5 của Adaptive Hybrid ({len(failures)} câu)', '']
    L += [describe(it) for it in failures[:args.max_cases]]
    L += [f'### 4.3 Thiếu nhãn: Adaptive Hybrid trả về passage liên quan mà nhãn A1 không ghi nhận ({len(label_gaps)} câu)', '']
    L += [describe(it, ('hybrid_opt',)) for it in label_gaps[:args.max_cases]]

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L[:40]))
    print(f'...\nĐã lưu: {out}')


if __name__ == '__main__':
    main()
