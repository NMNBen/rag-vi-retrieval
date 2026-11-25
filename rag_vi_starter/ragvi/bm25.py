"""BM25 (Okapi) thuần Python, chỉ mục đảo ngược trong bộ nhớ.

Đủ nhanh cho vài chục nghìn passage. idf dùng dạng log(1 + (N - df + 0.5) / (df + 0.5))
(luôn dương, như Lucene). Mỗi từ của truy vấn chỉ tính một lần.
"""
import heapq
import math
from collections import Counter, defaultdict


class BM25:
    def __init__(self, corpus_tokens, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(corpus_tokens)
        doc_len = [len(t) for t in corpus_tokens]
        avgdl = sum(doc_len) / max(1, self.n_docs)
        self.postings = defaultdict(list)
        for i, tokens in enumerate(corpus_tokens):
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))
        self.idf = {t: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        self.norm = [k1 * (1 - b + b * dl / avgdl) for dl in doc_len]

    def scores(self, query_tokens):
        acc = defaultdict(float)
        for term in dict.fromkeys(query_tokens):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf, k1 = self.idf[term], self.k1
            for i, tf in postings:
                acc[i] += idf * tf * (k1 + 1) / (tf + self.norm[i])
        return acc

    def search(self, query_tokens, k=10):
        """Trả về [(chỉ số passage, điểm)] giảm dần; hòa điểm thì chỉ số nhỏ trước (tất định)."""
        acc = self.scores(query_tokens)
        return heapq.nlargest(k, acc.items(), key=lambda x: (x[1], -x[0]))
