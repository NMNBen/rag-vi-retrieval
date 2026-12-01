"""Demo web RAG tiếng Việt đa lĩnh vực (FastAPI).

Chạy (từ thư mục rag_vi_starter):
  .venv\\Scripts\\python.exe demo/server.py           # http://127.0.0.1:8000
  .venv\\Scripts\\python.exe demo/server.py --port 8080 --no-dense

Sinh câu trả lời cần GEMINI_API_KEY (biến môi trường hoặc tệp rag_vi_starter/.env).
Không có khóa thì demo vẫn chạy phần truy xuất và so sánh phương pháp.
"""
import argparse
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ragvi.corpus import ROOT
from ragvi.engine import METHODS, SearchEngine
from ragvi.llm import GeminiClient, LLMError

STATIC = Path(__file__).resolve().parent / 'static'
RESULTS = ROOT / 'docs' / 'eval_results'
STATE = {'load_dense': True}


@asynccontextmanager
async def lifespan(app):
    print('Đang nạp corpus, chỉ mục BM25 và mô hình dense (~20 giây)...')
    STATE['engine'] = SearchEngine(load_dense=STATE['load_dense'])
    STATE['llm'] = GeminiClient()
    st = STATE['engine'].status()
    print(f"Sẵn sàng: {st['passages']} passage, dense={st['dense_model']}, "
          f"nạp trong {st['load_seconds']} s; Gemini: "
          f"{'đã cấu hình ' + STATE['llm'].model if STATE['llm'].configured else 'CHƯA có GEMINI_API_KEY'}")
    yield


app = FastAPI(title='RAG tiếng Việt đa lĩnh vực — Demo', lifespan=lifespan)
# Biểu đồ kết quả đánh giá (PNG) cho trang "Kết quả đánh giá"
app.mount('/results', StaticFiles(directory=RESULTS), name='results')


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    method: str = 'hybrid_opt'
    k: int = Field(5, ge=1, le=20)


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    k: int = Field(5, ge=1, le=20)


def _search(query, method, k):
    if method not in METHODS:
        raise HTTPException(400, f'Phương pháp không hợp lệ: {method}')
    try:
        return STATE['engine'].search(query, method, k)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get('/')
def index():
    return FileResponse(STATIC / 'index.html')


@app.get('/api/status')
def status():
    llm = STATE['llm']
    return {**STATE['engine'].status(), 'llm_configured': llm.configured, 'llm_model': llm.model}


@app.get('/api/overview')
def overview():
    """Số liệu cho trang tổng quan: corpus, bộ đánh giá, chất lượng + độ trễ từng retriever."""
    bench_path = RESULTS / 'latency' / 'latency_results.json'
    bench = json.loads(bench_path.read_text(encoding='utf-8')) if bench_path.exists() else None
    charts = [{'src': f'/results/{p}', 'title': t} for p, t in [
        ('latency/latency_tradeoff.png', 'Đánh đổi chất lượng – độ trễ'),
        ('finetuned_v2/retriever_comparison_test.png', 'So sánh retriever (test, e5 fine-tune v2)'),
        ('finetuned_v2/ndcg_by_type_test.png', 'NDCG@10 theo dạng câu hỏi'),
    ] if (RESULTS / p).exists()]
    return {
        'corpus': STATE['engine'].corpus_stats(),
        'retrievers': [{'key': r['key'], 'label': METHODS.get(r['key'], r['label']), **r['quality'],
                        'latency_mean': r['latency']['mean'], 'latency_p95': r['latency']['p95']}
                       for r in bench['retrievers']] if bench else [],
        'bench_env': bench['env'] if bench else None,
        'peak_mb': bench.get('peak_mb') if bench else None,
        'charts': charts,
    }


@app.get('/api/methods')
def methods():
    return STATE['engine'].methods()


@app.get('/api/samples')
def samples(n: int = 6, domain: str | None = None):
    return STATE['engine'].samples(n=min(max(n, 1), 20), domain=domain or None)


@app.post('/api/search')
def search(req: SearchRequest):
    return _search(req.query, req.method, req.k)


@app.post('/api/compare')
def compare(req: CompareRequest):
    engine = STATE['engine']
    runs = [_search(req.query, m['key'], req.k) for m in engine.methods() if m['available']]
    return {'query': req.query, 'runs': runs, 'eval': runs[0]['eval'] if runs else None}


@app.post('/api/ask')
def ask(req: SearchRequest):
    """Truy xuất rồi sinh câu trả lời có dẫn nguồn. Lỗi LLM không làm mất kết quả truy xuất."""
    result = _search(req.query, req.method, req.k)
    t0 = time.perf_counter()
    try:
        result['answer'] = STATE['llm'].answer(req.query, result['hits'])
    except LLMError as e:
        result['answer'] = None
        result['llm_error'] = str(e)
    result['total_ms'] = round(result['latency_ms'] + (time.perf_counter() - t0) * 1000)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--no-dense', action='store_true', help='Chỉ dùng BM25 (khởi động nhanh, ít RAM)')
    args = parser.parse_args()
    STATE['load_dense'] = not args.no_dense
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
