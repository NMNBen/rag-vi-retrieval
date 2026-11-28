"""Sinh câu trả lời có dẫn nguồn bằng Gemini API (REST, không cần SDK).

Cấu hình (biến môi trường hoặc tệp rag_vi_starter/.env — tệp này không đưa lên git):
  GEMINI_API_KEY=...            # tạo tại https://aistudio.google.com/apikey
  GEMINI_MODEL=gemini-3.6-flash # tùy chọn
  GEMINI_THINKING=low           # mức "suy nghĩ" của Gemini 3 (low/medium/high); để trống = mặc định của model

Đo thử 2026-11-28 (câu ngắn): gemini-3.6-flash + low ~2 s, đúng và có dẫn nguồn;
gemini-3.8-flash > 90 s (quá chậm cho demo); gemini-3.5-flash-lite ~2 s nhưng hay trả lời "không tìm thấy".
"""
import os
import time

import requests

from .corpus import ROOT

DEFAULT_MODEL = 'gemini-3.6-flash'
DEFAULT_THINKING = 'low'
API_URL = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'

SYSTEM_PROMPT = """Bạn là trợ lý hỏi đáp tiếng Việt trong một hệ thống RAG.
Quy tắc:
1. Chỉ dùng thông tin trong các đoạn tài liệu được cung cấp; không dùng kiến thức bên ngoài.
2. Sau mỗi ý, ghi nguồn bằng số thứ tự đoạn trong ngoặc vuông, ví dụ [1] hoặc [2][3].
3. Nếu các đoạn không chứa thông tin để trả lời, nói rõ: "Không tìm thấy thông tin trong các tài liệu được truy xuất." và không đoán.
4. Trả lời ngắn gọn, đúng trọng tâm, bằng tiếng Việt.
5. Với văn bản pháp luật: trích theo nội dung đoạn, không khẳng định văn bản còn hiệu lực ở thời điểm hiện tại."""


class LLMError(Exception):
    pass


def _load_dotenv():
    path = ROOT / '.env'
    if not path.exists():
        return
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_context(hits):
    blocks = []
    for n, h in enumerate(hits, 1):
        head = ' — '.join(x for x in (h.get('title'), h.get('section')) if x)
        blocks.append(f'[{n}] {head}\n{h["text"]}')
    return '\n\n'.join(blocks)


class GeminiClient:
    def __init__(self, api_key=None, model=None, timeout=60):
        _load_dotenv()
        self.api_key = api_key or os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
        self.model = model or os.environ.get('GEMINI_MODEL') or DEFAULT_MODEL
        self.thinking = os.environ.get('GEMINI_THINKING', DEFAULT_THINKING).strip()
        self.timeout = timeout

    @property
    def configured(self):
        return bool(self.api_key)

    def answer(self, question, hits, temperature=0.2):
        if not self.configured:
            raise LLMError('Chưa cấu hình GEMINI_API_KEY (đặt trong biến môi trường hoặc tệp .env)')
        prompt = (f'Các đoạn tài liệu:\n\n{build_context(hits)}\n\n'
                  f'Câu hỏi: {question}\n\nTrả lời (kèm số nguồn [n]):')
        body = {
            'systemInstruction': {'parts': [{'text': SYSTEM_PROMPT}]},
            'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
            'generationConfig': {'temperature': temperature},
        }
        if self.thinking:
            body['generationConfig']['thinkingConfig'] = {'thinkingLevel': self.thinking}
        t0 = time.perf_counter()
        try:
            resp = requests.post(API_URL.format(model=self.model), json=body, timeout=self.timeout,
                                 headers={'x-goog-api-key': self.api_key})
        except requests.RequestException as e:
            raise LLMError(f'Không kết nối được Gemini API: {e}') from e
        latency_ms = (time.perf_counter() - t0) * 1000

        if resp.status_code != 200:
            try:
                detail = resp.json().get('error', {}).get('message', resp.text[:300])
            except ValueError:
                detail = resp.text[:300]
            hints = {400: 'Yêu cầu không hợp lệ hoặc API key sai.',
                     403: 'API key không có quyền hoặc bị chặn.',
                     404: f'Không tìm thấy model "{self.model}"; đổi GEMINI_MODEL (vd. gemini-3.6-flash).',
                     429: 'Hết hạn mức (quota) của gói miễn phí; thử lại sau ít phút.'}
            raise LLMError(f'Gemini trả lỗi {resp.status_code}: {hints.get(resp.status_code, "")} {detail}'.strip())

        data = resp.json()
        candidates = data.get('candidates') or []
        if not candidates:
            reason = data.get('promptFeedback', {}).get('blockReason', 'không rõ')
            raise LLMError(f'Gemini không trả lời (lý do: {reason})')
        parts = candidates[0].get('content', {}).get('parts', [])
        text = ''.join(p.get('text', '') for p in parts if not p.get('thought'))
        usage = data.get('usageMetadata', {})
        return {'answer': text.strip(), 'model': self.model, 'latency_ms': round(latency_ms),
                'finish_reason': candidates[0].get('finishReason'),
                'tokens': {'prompt': usage.get('promptTokenCount'), 'output': usage.get('candidatesTokenCount')}}
