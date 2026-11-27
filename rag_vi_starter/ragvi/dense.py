"""Dense retrieval bằng Sentence Transformers; embedding passage được cache theo mô hình + SHA256 corpus."""
import json
import re
import time
from datetime import datetime, timezone

import numpy as np

from .corpus import INDEXES, ROOT, index_text

# Tiền tố bắt buộc theo hướng dẫn của từng mô hình (query, passage).
PREFIXES = {
    'intfloat/multilingual-e5-small': ('query: ', 'passage: '),
    'intfloat/multilingual-e5-base':  ('query: ', 'passage: '),
    'intfloat/multilingual-e5-large': ('query: ', 'passage: '),
    'BAAI/bge-m3': ('', ''),
    # Model fine-tuned từ e5-base (đặt trong models/e5-finetuned/ sau khi tải về từ Colab)
    'local:e5-finetuned': ('query: ', 'passage: '),
}
DEFAULT_MODEL = 'intfloat/multilingual-e5-base'


def _slug(name):
    return re.sub(r'[^A-Za-z0-9]+', '-', name).strip('-').lower()


class DenseIndex:
    def __init__(self, model_name, passages, manifest, batch_size=16, max_seq_length=512):
        from sentence_transformers import SentenceTransformer  # nạp chậm, chỉ khi cần

        if model_name not in PREFIXES:
            raise ValueError(f'Chưa khai báo tiền tố cho mô hình {model_name}; thêm vào PREFIXES')
        self.model_name = model_name
        self.q_prefix, p_prefix = PREFIXES[model_name]
        # Hỗ trợ model local: 'local:tên' → đọc từ thư mục models/<tên>
        hf_or_path = model_name
        if model_name.startswith('local:'):
            local_name = model_name[len('local:'):]
            hf_or_path = str(ROOT / 'models' / local_name)
        self.model = SentenceTransformer(hf_or_path, device='cpu')
        self.model.max_seq_length = max_seq_length
        sha = manifest['passages_sha256'][:12]
        path = INDEXES / f'dense_{_slug(model_name)}_{sha}.npy'
        if path.exists():
            self.emb = np.load(path)
            if self.emb.shape[0] != len(passages):
                raise ValueError(f'Cache {path.name} không khớp số passage; xóa tệp để mã hóa lại')
            print(f'Dense: dùng cache {path.name} {self.emb.shape}')
            return
        INDEXES.mkdir(parents=True, exist_ok=True)
        texts = [p_prefix + index_text(p) for p in passages]
        print(f'Dense: mã hóa {len(texts)} passage bằng {model_name} (CPU, có thể mất vài phút)...')
        start = time.perf_counter()
        self.emb = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=True).astype('float32')
        seconds = time.perf_counter() - start
        np.save(path, self.emb)
        path.with_suffix('.json').write_text(json.dumps({
            'model': model_name, 'passages': len(passages), 'dim': int(self.emb.shape[1]),
            'corpus_version': manifest['corpus_version'], 'passages_sha256': manifest['passages_sha256'],
            'max_seq_length': max_seq_length, 'encode_seconds': round(seconds, 1),
            'created_at': datetime.now(timezone.utc).isoformat()}, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Dense: xong trong {seconds:.0f}s -> {path.name}')

    def search(self, query, k=10):
        q = self.model.encode([self.q_prefix + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self.emb @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]
        return [(int(i), float(scores[i])) for i in top]
