"""Các chiến lược truy xuất dùng chung cho đánh giá (scripts/evaluation/evaluate.py) và demo web.

Mọi hàm trả về [(chỉ số passage, điểm)] giảm dần theo điểm. Điểm của Hybrid là điểm RRF.
"""
from .text import strip_accents, tokenize, tokenize_no_accent

RRF_K = 60


def is_no_diacritics(text):
    """Câu hỏi viết không dấu (nhận diện tự động, không dùng nhãn)."""
    return strip_accents(text).casefold() == text.casefold()


def bm25_search(bm25_idx, query, k):
    return bm25_idx.search(tokenize(query), k)


def bm25_noaccent_search(bm25_na_idx, query, k):
    return bm25_na_idx.search(tokenize_no_accent(query), k)


def rrf_fuse(weighted_pools, k, rrf_k=RRF_K):
    """Reciprocal Rank Fusion có trọng số: điểm = Σ w / (rrf_k + rank)."""
    scores = {}
    for ranked, w in weighted_pools:
        for rank, (idx, _) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + w / (rrf_k + rank)
    top = sorted(scores, key=scores.get, reverse=True)[:k]
    return [(i, scores[i]) for i in top]


def hybrid_search(bm25_idx, bm25_na_idx, dense_idx, query, k, rrf_k=RRF_K):
    """Hybrid-RRF cơ bản (Adaptive): câu không dấu thì bỏ BM25 có dấu; các nguồn trọng số bằng nhau."""
    pools = []
    if not is_no_diacritics(query):
        pools.append((bm25_idx.search(tokenize(query), k * 2), 1.0))
    pools.append((bm25_na_idx.search(tokenize_no_accent(query), k * 2), 1.0))
    if dense_idx:
        pools.append((dense_idx.search(query, k * 2), 1.0))
    return rrf_fuse(pools, k, rrf_k)


def hybrid_opt_search(bm25_idx, bm25_na_idx, dense_idx, query, k, rrf_k=RRF_K):
    """Adaptive Hybrid tối ưu (cấu hình C_dense_boost chọn trên dev bằng tune_hybrid.py):
    - câu không dấu → chỉ BM25-noaccent (Dense gần như không hiểu câu không dấu)
    - câu thường    → BM25 (w=1) + BM25-noaccent (w=0.5) + Dense (w=2)
    """
    if is_no_diacritics(query):
        return bm25_na_idx.search(tokenize_no_accent(query), k)
    pools = [
        (bm25_idx.search(tokenize(query), k * 2), 1.0),
        (bm25_na_idx.search(tokenize_no_accent(query), k * 2), 0.5),
    ]
    if dense_idx:
        pools.append((dense_idx.search(query, k * 2), 2.0))
    return rrf_fuse(pools, k, rrf_k)
