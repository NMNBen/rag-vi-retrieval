"""Kiểm tra nhanh tập tài liệu/passage và nhãn sau khi biên soạn."""
import json
from collections import Counter
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    docs = read_jsonl(ROOT / 'data/processed/documents.jsonl')
    ps = read_jsonl(ROOT / 'data/processed/passages.jsonl')
    qs = read_jsonl(ROOT / 'data/eval/queries.jsonl')
    qrels = read_jsonl(ROOT / 'data/eval/qrels.jsonl')
    print('Documents:', len(docs), '| Passages:', len(ps), '| Queries:', len(qs), '| Qrels:', len(qrels))
    print('Tài liệu theo lĩnh vực:', dict(Counter(x['domain'] for x in docs)))
    print('Passages theo lĩnh vực:', dict(Counter(x['domain'] for x in ps)))
    for name, values in [('doc_id', [x['doc_id'] for x in docs]),
                         ('passage_id', [x['passage_id'] for x in ps]),
                         ('query_id', [x['query_id'] for x in qs])]:
        if len(values) != len(set(values)):
            print('CẢNH BÁO: ID trùng:', name)
    pid, qid = {x['passage_id'] for x in ps}, {x['query_id'] for x in qs}
    for a in qrels:
        if a['passage_id'] not in pid or a['query_id'] not in qid:
            print('CẢNH BÁO: Qrel tham chiếu ID không tồn tại:', a)
    if qs and not qrels:
        print('CẢNH BÁO: Có câu hỏi nhưng chưa có nhãn qrels.')
    known = {x['query_id'] for x in qrels if x['relevance'] > 0}
    if qs:
        print('Câu hỏi chưa có ít nhất 1 nhãn dương:', sorted(qid - known))


if __name__ == '__main__':
    main()
