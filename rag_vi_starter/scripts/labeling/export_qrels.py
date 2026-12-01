"""Xuất qrels từ judgments, gán split dev/test, báo cáo độ phủ và độ đồng thuận giữa người gán.

- Nhãn chính thức: của --adjudicator (nếu đã phân xử) hoặc --primary.
- Câu hỏi có ứng viên trong pool chưa chấm bị loại khỏi qrels (trừ khi --allow-incomplete).
- Split gán theo TÀI LIỆU NGUỒN (doc của source_passage_id) và cân bằng theo lĩnh vực:
  câu hỏi viết từ cùng một tài liệu luôn cùng tập -> giảm rò rỉ dev/test.
  Split đã gán thì giữ nguyên (đóng băng); chỉ gán cho câu hỏi mới.
Tắt annotate_app trước khi chạy (script ghi lại queries.jsonl khi gán split).
"""
import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from ragvi.corpus import EVAL, load_passages, read_jsonl, write_jsonl_atomic  # noqa: E402


def cohen_kappa(pairs):
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def assign_splits(queries, doc_of, dev_ratio):
    group = lambda q: doc_of.get(q.get('source_passage_id')) or 'NOSEED_' + q['query_id']  # noqa: E731
    frozen = {group(q): q['split'] for q in queries if q.get('split')}
    counts = defaultdict(Counter)
    for q in queries:
        if q.get('split'):
            counts[q['domain']][q['split']] += 1
    new_groups = defaultdict(list)
    for q in queries:
        if not q.get('split'):
            g = group(q)
            if g in frozen:
                q['split'] = frozen[g]
                counts[q['domain']][q['split']] += 1
            else:
                new_groups[(q['domain'], g)].append(q)
    for (domain, g), qs in sorted(new_groups.items(), key=lambda x: hashlib.sha1(x[0][1].encode()).hexdigest()):
        c = counts[domain]
        total = c['dev'] + c['test'] + len(qs)
        # chọn tập làm tỷ lệ dev của lĩnh vực gần dev_ratio nhất; hòa -> test
        split = 'dev' if abs((c['dev'] + len(qs)) / total - dev_ratio) < abs(c['dev'] / total - dev_ratio) else 'test'
        for q in qs:
            q['split'] = split
        c[split] += len(qs)
        frozen[g] = split
    return sum(len(v) for v in new_groups.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--primary', default='A1')
    parser.add_argument('--adjudicator', default=None, help='Mã người phân xử bất đồng (nếu có)')
    parser.add_argument('--dev-ratio', type=float, default=0.3)
    parser.add_argument('--allow-incomplete', action='store_true')
    args = parser.parse_args()

    doc_of = {p['passage_id']: p['doc_id'] for p in load_passages()}
    all_queries = read_jsonl(EVAL / 'queries.jsonl')
    queries = [q for q in all_queries if q.get('status') != 'dropped']
    pool = {e['query_id']: [c['passage_id'] for c in e['candidates']] for e in read_jsonl(EVAL / 'pool.jsonl')}
    latest = {}
    for j in read_jsonl(EVAL / 'judgments.jsonl'):
        latest[(j['annotator'], j['query_id'], j['passage_id'])] = j['relevance']

    # ---- nhãn chính thức + độ phủ
    qrels, skipped, no_positive = [], [], []
    for q in queries:
        qid = q['query_id']
        cands = pool.get(qid, [])
        labels = {}
        for pid in cands:
            for who in (args.adjudicator, args.primary):
                if who and (who, qid, pid) in latest:
                    labels[pid] = latest[(who, qid, pid)]
                    break
        missing = len(cands) - len(labels)
        if not cands or (missing and not args.allow_incomplete):
            skipped.append((qid, missing if cands else 'chưa có pool'))
            continue
        positives = {pid: r for pid, r in labels.items() if r > 0}
        if q.get('has_answer', True) and not positives:
            no_positive.append(qid)
        qrels += [{'query_id': qid, 'passage_id': pid, 'relevance': r} for pid, r in sorted(positives.items())]
    included = {r['query_id'] for r in qrels}

    # ---- split
    newly = assign_splits(queries, doc_of, args.dev_ratio)
    if newly:
        by_id = {q['query_id']: q for q in queries}
        write_jsonl_atomic(EVAL / 'queries.jsonl', [by_id.get(q['query_id'], q) for q in all_queries])
    write_jsonl_atomic(EVAL / 'qrels.jsonl', qrels)

    # ---- báo cáo
    print(f'Câu hỏi: {len(queries)} | đưa vào qrels: {len(included)} | cặp liên quan: {len(qrels)} '
          f'(nhãn 2: {sum(r["relevance"] == 2 for r in qrels)}) | gán split mới: {newly}')
    table = defaultdict(Counter)
    for q in queries:
        if q['query_id'] in included:
            table[q['domain']][q['split']] += 1
    for domain, c in sorted(table.items()):
        print(f'  {domain:10} dev={c["dev"]:3} test={c["test"]:3}')
    if included:
        print(f'Trung bình passage liên quan / câu: {len(qrels) / len(included):.2f}')
    if skipped:
        print(f'Chưa chấm xong ({len(skipped)}):', ', '.join(f'{q}({m})' for q, m in skipped[:15]), '...' if len(skipped) > 15 else '')
    if no_positive:
        print(f'CẢNH BÁO: {len(no_positive)} câu hỏi has_answer=true nhưng không có passage liên quan:', ', '.join(no_positive[:15]))

    # ---- đồng thuận giữa người gán
    others = sorted({a for a, _, _ in latest} - {args.primary, args.adjudicator})
    for other in others:
        pairs = [(r, latest[(other, q, p)]) for (a, q, p), r in latest.items()
                 if a == args.primary and (other, q, p) in latest]
        if not pairs:
            continue
        k3 = cohen_kappa(pairs)
        k2 = cohen_kappa([(a > 0, b > 0) for a, b in pairs])
        disagree = sum(a != b for a, b in pairs)
        print(f'Đồng thuận {args.primary} vs {other}: {len(pairs)} cặp chung | khớp {1 - disagree / len(pairs):.0%} '
              f'| kappa 3 mức={k3:.2f} | kappa liên quan/không={k2:.2f} | bất đồng: {disagree}')


if __name__ == '__main__':
    main()
