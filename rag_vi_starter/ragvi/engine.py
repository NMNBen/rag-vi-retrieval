"""Bộ máy truy xuất cho demo: nạp corpus + chỉ mục một lần, tìm theo 5 phương pháp."""
import random
import time
from collections import defaultdict

from . import retrievers
from .bm25 import BM25
from .corpus import EVAL, ROOT, load_manifest, load_passages, read_jsonl
from .text import tokenize, tokenize_no_accent

METHODS = {
    'bm25': 'BM25 (âm tiết)',
    'bm25_na': 'BM25-noaccent',
    'dense': 'Dense (e5)',
    'hybrid': 'Hybrid-RRF',
    'hybrid_opt': 'Adaptive Hybrid (đề xuất)',
}
DOMAIN_VI = {'education': 'Giáo dục', 'general': 'Bách khoa', 'it': 'CNTT', 'law': 'Pháp luật'}
QUERY_TYPE_VI = {'verbatim': 'Nguyên văn', 'paraphrase': 'Diễn đạt lại', 'terminology': 'Thuật ngữ',
                 'reference': 'Tham chiếu', 'keyword': 'Từ khóa', 'no_diacritics': 'Không dấu'}
FINETUNED = 'local:e5-vi-finetuned-v2'


def _norm(text):
    return ' '.join(text.split()).casefold()


class SearchEngine:
    def __init__(self, dense_model=None, load_dense=True):
        t0 = time.perf_counter()
        self.passages = load_passages()
        self.manifest = load_manifest()
        self.bm25 = BM25([tokenize(p['text']) for p in self.passages])
        self.bm25_na = BM25([tokenize_no_accent(p['text']) for p in self.passages])

        self.dense, self.dense_model = None, None
        if load_dense:
            from .dense import DEFAULT_MODEL, DenseIndex
            if dense_model is None:
                ft_dir = ROOT / 'models' / FINETUNED.removeprefix('local:')
                dense_model = FINETUNED if (ft_dir / 'config.json').exists() else DEFAULT_MODEL
            self.dense = DenseIndex(dense_model, self.passages, self.manifest)
            self.dense_model = dense_model

        # Bộ đánh giá: để đánh dấu passage đúng khi câu hỏi nằm trong tập câu hỏi có nhãn
        self.queries = [q for q in read_jsonl(EVAL / 'queries.jsonl')
                        if q.get('status') != 'dropped' and q.get('has_answer', True)]
        self.query_by_text = {_norm(q['query']): q for q in self.queries}
        self.qrels = defaultdict(dict)
        for r in read_jsonl(EVAL / 'qrels.jsonl'):
            self.qrels[r['query_id']][r['passage_id']] = r['relevance']
        self.load_seconds = time.perf_counter() - t0

    # ── thông tin ────────────────────────────────────────────────────────────
    def methods(self):
        return [{'key': k, 'label': v, 'available': k in ('bm25', 'bm25_na') or self.dense is not None}
                for k, v in METHODS.items()]

    def status(self):
        return {'passages': len(self.passages), 'corpus_version': self.manifest.get('corpus_version'),
                'dense_model': self.dense_model, 'load_seconds': round(self.load_seconds, 1),
                'eval_queries': len(self.queries)}

    def corpus_stats(self):
        """Số tài liệu/passage theo lĩnh vực và số câu hỏi đánh giá theo split."""
        docs, psg = defaultdict(set), defaultdict(int)
        for p in self.passages:
            docs[p['domain']].add(p['doc_id'])
            psg[p['domain']] += 1
        q_split = defaultdict(int)
        q_domain = defaultdict(int)
        for q in self.queries:
            q_split[q.get('split') or 'none'] += 1
            q_domain[q.get('domain')] += 1
        return {
            'domains': [{'key': d, 'label': DOMAIN_VI.get(d, d), 'documents': len(docs[d]),
                         'passages': psg[d], 'queries': q_domain.get(d, 0)} for d in sorted(psg)],
            'documents': sum(len(v) for v in docs.values()), 'passages': len(self.passages),
            'queries': len(self.queries), 'splits': dict(q_split),
        }

    def eval_query(self, query):
        """Câu hỏi có trong bộ đánh giá không (so khớp nguyên văn, bỏ khác biệt khoảng trắng/hoa thường)."""
        return self.query_by_text.get(_norm(query))

    def samples(self, n=6, domain=None, split='test', seed=None):
        pool = [q for q in self.queries if q.get('split') == split
                and (domain is None or q.get('domain') == domain)]
        rng = random.Random(seed)
        picked = rng.sample(pool, min(n, len(pool)))
        return [{'query': q['query'], 'domain': DOMAIN_VI.get(q.get('domain'), q.get('domain')),
                 'query_type': QUERY_TYPE_VI.get(q.get('query_type'), q.get('query_type'))} for q in picked]

    # ── tìm kiếm ─────────────────────────────────────────────────────────────
    def route(self, query, method):
        """Mô tả ngắn cách phương pháp xử lý câu hỏi này (để giải thích trên giao diện)."""
        plain = retrievers.is_no_diacritics(query)
        if method == 'hybrid_opt':
            return ('Câu không dấu → chỉ dùng BM25-noaccent' if plain
                    else 'Câu có dấu → RRF: BM25 ×1 + BM25-noaccent ×0,5 + Dense ×2')
        if method == 'hybrid':
            return ('Câu không dấu → RRF: BM25-noaccent + Dense' if plain
                    else 'RRF: BM25 + BM25-noaccent + Dense (trọng số bằng nhau)')
        if method == 'dense' and plain:
            return 'Lưu ý: Dense gần như không hiểu câu không dấu'
        return None

    def _raw_search(self, query, method, k):
        if method == 'bm25':
            return retrievers.bm25_search(self.bm25, query, k)
        if method == 'bm25_na':
            return retrievers.bm25_noaccent_search(self.bm25_na, query, k)
        if self.dense is None:
            raise ValueError('Chưa nạp mô hình dense; phương pháp này không khả dụng')
        if method == 'dense':
            return self.dense.search(query, k)
        if method == 'hybrid':
            return retrievers.hybrid_search(self.bm25, self.bm25_na, self.dense, query, k)
        if method == 'hybrid_opt':
            return retrievers.hybrid_opt_search(self.bm25, self.bm25_na, self.dense, query, k)
        raise ValueError(f'Phương pháp không hợp lệ: {method}')

    def search(self, query, method='hybrid_opt', k=5):
        query = query.strip()
        if not query:
            raise ValueError('Câu hỏi rỗng')
        t0 = time.perf_counter()
        hits = self._raw_search(query, method, k)
        latency_ms = (time.perf_counter() - t0) * 1000

        evq = self.eval_query(query)
        qrel = self.qrels.get(evq['query_id'], {}) if evq else {}
        results = []
        for rank, (i, score) in enumerate(hits, 1):
            p = self.passages[i]
            results.append({
                'rank': rank, 'passage_id': p['passage_id'], 'doc_id': p['doc_id'],
                'domain': p.get('domain'), 'domain_vi': DOMAIN_VI.get(p.get('domain'), p.get('domain')),
                'title': p.get('title'), 'section': p.get('section'), 'source_url': p.get('source_url'),
                'machine_translated': bool(p.get('machine_translated')), 'text': p['text'],
                'score': round(float(score), 4),
                'relevance': qrel.get(p['passage_id'], 0) if evq else None,
            })
        return {
            'method': method, 'label': METHODS[method], 'k': k, 'latency_ms': round(latency_ms, 1),
            'route': self.route(query, method), 'hits': results,
            'eval': ({'query_id': evq['query_id'], 'split': evq.get('split'),
                      'domain': DOMAIN_VI.get(evq.get('domain'), evq.get('domain')),
                      'query_type': QUERY_TYPE_VI.get(evq.get('query_type'), evq.get('query_type')),
                      'n_relevant': sum(1 for r in qrel.values() if r > 0)} if evq else None),
        }
