"""Công cụ web cục bộ để (1) soạn câu hỏi từ passage ngẫu nhiên và (2) chấm nhãn pool 0/1/2.

Chạy:  python scripts/labeling/annotate_app.py --annotator A1      rồi mở http://127.0.0.1:8765
Chỉ dùng thư viện chuẩn Python. Chỉ lắng nghe 127.0.0.1 (máy cục bộ).

Tệp dữ liệu (data/eval/):
- queries.jsonl   : câu hỏi (ghi đè nguyên tử khi thêm/sửa)
- pool.jsonl      : ứng viên cần chấm (tạo bởi scripts/labeling/pool_candidates.py; app chỉ thêm ứng viên thủ công)
- judgments.jsonl : nhật ký nhãn, CHỈ GHI THÊM; nhãn mới nhất của (annotator, query, passage) có hiệu lực
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
import threading
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.stdout.reconfigure(encoding='utf-8')

from ragvi.bm25 import BM25  # noqa: E402
from ragvi.corpus import (DOMAINS, EVAL, QUERY_TYPES, append_jsonl, index_text, load_manifest,  # noqa: E402
                          load_passages, read_jsonl, write_jsonl_atomic)
from ragvi.text import strip_accents, tokenize, tokenize_no_accent  # noqa: E402

Q_PATH, POOL_PATH, J_PATH = EVAL / 'queries.jsonl', EVAL / 'pool.jsonl', EVAL / 'judgments.jsonl'
OFF_TOPIC_THRESHOLD = 0.25
LOCK = threading.Lock()


class State:
    def __init__(self, annotator, audit_path=None):
        self.annotator = annotator
        # Chế độ kiểm tra mẫu (--audit): chỉ hiện các câu trong mẫu, ứng viên lấy từ tệp mẫu thay vì pool
        self.audit = None
        if audit_path:
            data = json.loads(Path(audit_path).read_text(encoding='utf-8'))
            self.audit = {it['query_id']: it['candidates'] for it in data['queries']}
        self.manifest = load_manifest()
        self.passages = load_passages()
        self.by_id = {p['passage_id']: p for p in self.passages}
        self.by_doc_index = {(p['doc_id'], p['passage_index']): p['passage_id'] for p in self.passages}
        self.docs_by_domain = {}
        for p in self.passages:
            self.docs_by_domain.setdefault(p['domain'], {}).setdefault(p['doc_id'], []).append(p['passage_id'])
        print('Lập chỉ mục BM25 cho ô "Tìm thêm"...')
        self.bm25 = BM25([tokenize(index_text(p)) for p in self.passages])
        self.df_plain = Counter()  # tần suất tài liệu của token không dấu, dùng cho kiểm tra lệch đề
        for p in self.passages:
            self.df_plain.update(set(tokenize_no_accent(index_text(p))))

    # ---------------------------------------------------------------- tiện ích
    def queries(self):
        return read_jsonl(Q_PATH)

    def pool(self):
        return {e['query_id']: e for e in read_jsonl(POOL_PATH)}

    def candidates(self, qid, pool):
        """[{passage_id, via}] cần chấm cho câu hỏi. Chế độ audit: ứng viên của mẫu + passage thêm thủ công."""
        entry = pool.get(qid, {}).get('candidates', [])
        if self.audit is None:
            return entry
        cands = [{'passage_id': pid, 'via': {'audit': True}} for pid in self.audit.get(qid, [])]
        seen = {c['passage_id'] for c in cands}
        cands += [c for c in entry if 'manual' in c['via'] and c['passage_id'] not in seen]
        return cands

    def judgments(self, annotator=None):
        latest = {}
        for j in read_jsonl(J_PATH):
            if annotator is None or j['annotator'] == annotator:
                latest[(j['annotator'], j['query_id'], j['passage_id'])] = j
        return latest

    def passage_view(self, pid):
        p = self.by_id[pid]
        prev_id = self.by_doc_index.get((p['doc_id'], p['passage_index'] - 1))
        next_id = self.by_doc_index.get((p['doc_id'], p['passage_index'] + 1))
        return {k: p.get(k) for k in ('passage_id', 'doc_id', 'domain', 'title', 'section', 'text',
                                       'source_url', 'machine_translated')} | {'prev_id': prev_id, 'next_id': next_id}

    # ---------------------------------------------------------------- API
    def stats(self):
        qs = [q for q in self.queries() if q.get('status') != 'dropped']
        matrix = {d: {t: 0 for t in QUERY_TYPES} for d in DOMAINS}
        for q in qs:
            matrix.setdefault(q['domain'], {}).setdefault(q['query_type'], 0)
            matrix[q['domain']][q['query_type']] += 1
        pool, judged = self.pool(), self.judgments(self.annotator)
        if self.audit is not None:
            qs_scope = [q for q in qs if q['query_id'] in self.audit]
            todo = {(q['query_id'], c['passage_id']) for q in qs_scope for c in self.candidates(q['query_id'], pool)}
            need, done = len(todo), sum(1 for (_, qid, pid) in judged if (qid, pid) in todo)
        else:
            need = sum(len(pool[q['query_id']]['candidates']) for q in qs if q['query_id'] in pool)
            done = sum(1 for (a, qid, pid) in judged if qid in pool and any(c['passage_id'] == pid for c in pool[qid]['candidates']))
        return {'annotator': self.annotator + (' · KIỂM TRA MẪU' if self.audit is not None else ''),
                'corpus_version': self.manifest['corpus_version'],
                'queries': len(qs), 'matrix': matrix, 'types': QUERY_TYPES, 'domains': DOMAINS,
                'pooled_queries': sum(q['query_id'] in pool for q in qs), 'pairs_total': need, 'pairs_judged': done}

    def random_passage(self, domain):
        used = {q.get('source_passage_id') for q in self.queries()}
        docs = self.docs_by_domain.get(domain) or {}
        rng = random.SystemRandom()
        for _ in range(200):  # chọn tài liệu trước (đều theo tài liệu) rồi mới chọn passage
            pid = rng.choice(docs[rng.choice(list(docs))])
            p = self.by_id[pid]
            if pid not in used and p['word_count'] >= 60 and p.get('section') not in ('Phần mở đầu', 'Phần kết'):
                return self.passage_view(pid)
        raise ValueError('Không tìm được passage phù hợp')

    def check_query(self, body):
        """Tỷ lệ 'độ hiếm' (IDF) của từ trong câu hỏi xuất hiện trong đoạn đề bài.

        Hiệu chỉnh trên corpus v3: câu hỏi đúng đề >= ~0.30, câu hỏi gắn nhầm đoạn thường < 0.25.
        Chỉ dùng để nhắc người soạn kiểm tra lại, không chặn lưu.
        """
        p = self.by_id.get(body.get('source_passage_id') or '')
        query = str(body.get('query', ''))
        if p is None or not query.strip():
            return {'coverage': None, 'warn': False}
        if strip_accents(query) == query:
            tok, df = tokenize_no_accent, self.df_plain
            q_terms = {w for w in tok(query) if len(w) > 1}
        else:
            tok, df = tokenize, None
            q_terms = {w for w in tok(query) if len(w) > 1}
        p_terms = set(tok(index_text(p)))
        n = len(self.passages)

        def idf(w):
            if df is None:
                return self.bm25.idf.get(w, math.log(1 + (n + 0.5) / 0.5))
            return math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
        total = sum(idf(w) for w in q_terms)
        coverage = sum(idf(w) for w in q_terms & p_terms) / total if total else 1.0
        return {'coverage': round(coverage, 2), 'warn': coverage < OFF_TOPIC_THRESHOLD}

    def add_query(self, body):
        text = ' '.join(str(body.get('query', '')).split())
        qtype, seed = body.get('query_type'), body.get('source_passage_id') or None
        if len(text) < 5:
            raise ValueError('Câu hỏi quá ngắn')
        if qtype not in QUERY_TYPES:
            raise ValueError('query_type không hợp lệ')
        if seed and seed not in self.by_id:
            raise ValueError('source_passage_id không tồn tại')
        domain = self.by_id[seed]['domain'] if seed else body.get('domain')
        if domain not in DOMAINS:
            raise ValueError('Thiếu lĩnh vực')
        with LOCK:
            qs = self.queries()
            if any(q['query'].casefold() == text.casefold() and q.get('status') != 'dropped' for q in qs):
                raise ValueError('Câu hỏi này đã tồn tại')
            n = max([int(m[1]) for q in qs if (m := re.match(r'Q(\d+)$', q['query_id']))] + [0]) + 1
            q = {'query_id': f'Q{n:04d}', 'query': text, 'domain': domain, 'query_type': qtype,
                 'has_answer': bool(body.get('has_answer', True)), 'source_passage_id': seed, 'split': None,
                 'author': self.annotator, 'created_at': datetime.now(timezone.utc).isoformat(),
                 'note': str(body.get('note', '')).strip() or None}
            write_jsonl_atomic(Q_PATH, qs + [q])
        return q

    def update_query(self, body):
        qid = body.get('query_id')
        with LOCK:
            qs = self.queries()
            target = next((q for q in qs if q['query_id'] == qid), None)
            if target is None:
                raise ValueError('Không tìm thấy câu hỏi')
            has_labels = any(k[1] == qid for k in self.judgments())
            if 'status' in body:
                if self.audit is not None:
                    raise ValueError('Đang ở chế độ kiểm tra mẫu: không loại bỏ câu hỏi (sẽ làm đổi tập test). '
                                     'Hãy chấm 0 và ghi chú lý do vào ô ghi chú.')
                if body['status'] not in ('dropped', 'active'):
                    raise ValueError('status không hợp lệ')
                target['status'] = body['status']
            for field in ('query', 'query_type', 'note'):
                if field in body and body[field] != target.get(field):
                    if has_labels and field != 'note':
                        raise ValueError('Câu hỏi đã có nhãn; không sửa nội dung/dạng (hãy loại bỏ và tạo câu mới)')
                    if field == 'query_type' and body[field] not in QUERY_TYPES:
                        raise ValueError('query_type không hợp lệ')
                    target[field] = ' '.join(str(body[field]).split()) if field == 'query' else body[field]
            write_jsonl_atomic(Q_PATH, qs)
        return target

    def query_list(self):
        pool, judged = self.pool(), self.judgments(self.annotator)
        out = []
        for q in self.queries():
            if self.audit is not None and q['query_id'] not in self.audit:
                continue
            cands = [c['passage_id'] for c in self.candidates(q['query_id'], pool)]
            labels = [judged[(self.annotator, q['query_id'], pid)]['relevance'] for pid in cands
                      if (self.annotator, q['query_id'], pid) in judged]
            seed = self.by_id.get(q.get('source_passage_id') or '')
            out.append(q | {'pool_size': len(cands), 'judged': len(labels), 'positives': sum(r > 0 for r in labels),
                            'source_title': seed['title'] if seed else None})
        return out

    def query_detail(self, qid):
        q = next((q for q in self.queries() if q['query_id'] == qid), None)
        if q is None:
            raise ValueError('Không tìm thấy câu hỏi')
        judged = self.judgments(self.annotator)
        cands = []
        for c in self.candidates(qid, self.pool()):
            j = judged.get((self.annotator, qid, c['passage_id']))
            cands.append(self.passage_view(c['passage_id']) | {
                'manual': 'manual' in c['via'], 'relevance': j['relevance'] if j else None,
                'note': j.get('note') if j else None})
        # Thứ tự giả ngẫu nhiên cố định theo câu hỏi: không lộ hệ thống/thứ hạng -> chấm "mù".
        cands.sort(key=lambda c: hashlib.sha1(f'{qid}|{c["passage_id"]}'.encode()).hexdigest())
        return {'query': q, 'candidates': cands}

    def judge(self, body):
        qid, pid, rel = body.get('query_id'), body.get('passage_id'), body.get('relevance')
        if rel not in (0, 1, 2):
            raise ValueError('relevance phải là 0, 1 hoặc 2')
        if pid not in self.by_id:
            raise ValueError('passage_id không tồn tại')
        if all(c['passage_id'] != pid for c in self.candidates(qid, self.pool())):
            raise ValueError('Passage không thuộc pool của câu hỏi này')
        rec = {'query_id': qid, 'passage_id': pid, 'relevance': rel, 'annotator': self.annotator,
               'at': datetime.now(timezone.utc).isoformat(), 'note': (body.get('note') or '').strip() or None,
               'corpus_version': self.manifest['corpus_version']}
        with LOCK:
            append_jsonl(J_PATH, rec)
        return rec

    def pool_add(self, body):
        qid, pid = body.get('query_id'), body.get('passage_id')
        if pid not in self.by_id:
            raise ValueError('passage_id không tồn tại')
        with LOCK:
            pool = self.pool()
            entry = pool.get(qid)
            if entry is None:
                if not any(q['query_id'] == qid for q in self.queries()):
                    raise ValueError('Không tìm thấy câu hỏi')
                entry = pool[qid] = {'query_id': qid, 'corpus_version': self.manifest['corpus_version'],
                                     'passages_sha256': self.manifest['passages_sha256'], 'candidates': []}
            if all(c['passage_id'] != pid for c in entry['candidates']):
                entry['candidates'].append({'passage_id': pid, 'via': {'manual': self.annotator}})
                write_jsonl_atomic(POOL_PATH, sorted(pool.values(), key=lambda e: e['query_id']))
        return {'ok': True}

    def search(self, text, k=10):
        return [self.passage_view(self.passages[i]['passage_id']) | {'score': round(s, 2)}
                for i, s in self.bm25.search(tokenize(text), k)]


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, code, payload, ctype='application/json; charset=utf-8'):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def handle_api(self, method):
            url = urlparse(self.path)
            qs = {k: v[0] for k, v in parse_qs(url.query).items()}
            body = {}
            if method == 'POST':
                if self.headers.get('Origin') not in (None, f'http://{self.headers.get("Host")}'):
                    return self.send(403, {'error': 'Origin không hợp lệ'})
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))).decode('utf-8') or '{}')
                    if not isinstance(body, dict):
                        raise ValueError
                except ValueError:
                    return self.send(400, {'error': 'Body phải là JSON object mã hóa UTF-8'})
            routes = {
                ('GET', '/api/stats'): lambda: state.stats(),
                ('GET', '/api/random_passage'): lambda: state.random_passage(qs.get('domain')),
                ('GET', '/api/passage'): lambda: state.passage_view(qs['id']),
                ('GET', '/api/queries'): lambda: state.query_list(),
                ('GET', '/api/query'): lambda: state.query_detail(qs.get('id')),
                ('GET', '/api/search'): lambda: state.search(qs.get('q', ''), int(qs.get('k', 10))),
                ('POST', '/api/queries'): lambda: state.add_query(body),
                ('POST', '/api/check_query'): lambda: state.check_query(body),
                ('POST', '/api/query_update'): lambda: state.update_query(body),
                ('POST', '/api/judge'): lambda: state.judge(body),
                ('POST', '/api/pool_add'): lambda: state.pool_add(body),
            }
            route = routes.get((method, url.path))
            if route is None:
                return self.send(404, {'error': 'Không có API này'})
            try:
                return self.send(200, route())
            except (ValueError, KeyError) as exc:
                return self.send(400, {'error': str(exc)})
            except Exception as exc:  # không để request treo; in lỗi ra console để sửa
                import traceback
                traceback.print_exc()
                return self.send(500, {'error': f'Lỗi máy chủ: {exc}'})

        def do_GET(self):
            if urlparse(self.path).path in ('/', '/index.html'):
                return self.send(200, PAGE.encode('utf-8'), 'text/html; charset=utf-8')
            return self.handle_api('GET')

        def do_POST(self):
            return self.handle_api('POST')
    return Handler


PAGE = r'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>Gán nhãn truy xuất</title>
<style>
 body{font-family:system-ui,Segoe UI,sans-serif;margin:0;background:#f5f6f8;color:#1d2330}
 header{background:#1d2330;color:#fff;padding:8px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
 header button{background:none;border:0;color:#aab;font-size:15px;cursor:pointer;padding:6px 10px}
 header button.on{color:#fff;border-bottom:2px solid #6cf}
 #stat{margin-left:auto;font-size:13px;color:#ccd}
 main{padding:16px;max-width:1300px;margin:auto}
 .card{background:#fff;border:1px solid #dde;border-radius:8px;padding:12px 14px;margin:10px 0}
 .card:focus{outline:3px solid #6cf}
 .meta{font-size:12px;color:#667;margin-bottom:6px}
 .badge{display:inline-block;font-size:11px;padding:1px 6px;border-radius:9px;background:#eef;margin-left:6px}
 .mt{background:#fde8c8}
 .txt{line-height:1.55;white-space:pre-wrap}
 mark{background:#fff1a8}
 textarea,input,select{font:inherit;padding:6px;border:1px solid #ccd;border-radius:6px}
 textarea{width:100%;box-sizing:border-box}
 button.b{padding:6px 12px;border-radius:6px;border:1px solid #99a;background:#fff;cursor:pointer}
 button.p{background:#2a6df4;color:#fff;border-color:#2a6df4}
 .rel button{min-width:44px}
 .rel button.sel0{background:#e0e0e0}.rel button.sel1{background:#ffe08a}.rel button.sel2{background:#8fe0a0}
 .grid{display:grid;grid-template-columns:330px 1fr;gap:16px}
 .ql{max-height:80vh;overflow:auto}
 .qi{padding:6px 8px;border-radius:6px;cursor:pointer;font-size:14px;border-bottom:1px solid #eee}
 .qi:hover,.qi.on{background:#e4ecff}
 .done{color:#1a7f37}.part{color:#b26b00}.drop{text-decoration:line-through;color:#999}
 table.m{border-collapse:collapse;font-size:13px}table.m td,table.m th{border:1px solid #ccd;padding:3px 8px;text-align:center}
 .ctx{color:#667;font-size:13px;border-left:3px solid #ccd;padding-left:8px;margin:6px 0}
 .err{color:#b00020}
 .help{font-size:13px;color:#556}
</style></head><body>
<header><b>Gán nhãn truy xuất</b>
 <button id="t1" class="on" onclick="tab(1)">1. Soạn câu hỏi</button>
 <button id="t2" onclick="tab(2)">2. Chấm nhãn</button>
 <span id="stat"></span></header>
<main>
<section id="s1">
 <div class="card" style="background:#eef4ff;border-color:#b8ccf5"><b>Cách làm:</b> công cụ này <u>không trả lời câu hỏi</u>.
 Nó đưa cho bạn một <b>đoạn văn làm đề bài</b> → bạn <b>đọc đoạn đó</b> → viết một câu hỏi mà <b>chính đoạn đó trả lời được</b>.
 Không ưng đoạn văn thì bấm "Đoạn ngẫu nhiên" để đổi; không viết câu hỏi về chủ đề khác với đoạn đang hiển thị.
 <div class="help">Ưu tiên ô ít câu hỏi trong bảng. Dạng <i>diễn đạt lại</i>: tránh lặp từ của đoạn văn.
 Với tài liệu <span class="badge mt">dịch máy</span>, dùng thuật ngữ chuẩn thay vì thuật ngữ dịch sai.</div></div>
 <div id="matrix"></div>
 <p>Lĩnh vực: <select id="dom"></select> <button class="b" onclick="randomP()">Đoạn ngẫu nhiên (R)</button></p>
 <div id="pview"></div>
 <div class="card">
  <textarea id="qtext" rows="2" placeholder="Viết câu hỏi mà ĐOẠN VĂN Ở TRÊN trả lời được..."></textarea>
  <p>Dạng: <select id="qtype"></select>
   <button class="b" onclick="noAccent()">Bỏ dấu</button>
   <label title="Dùng hiếm (~1/15 câu): câu hỏi mà TOÀN BỘ corpus không trả lời được"><input type="checkbox" id="noans"> Không có đáp án trong corpus (hiếm dùng)</label>
   <input id="qnote" placeholder="Ghi chú (tùy chọn)" size="30">
   <button class="b p" onclick="saveQ()">Lưu câu hỏi (Ctrl+Enter)</button> <span id="qmsg"></span></p>
 </div>
 <h3>Câu hỏi gần đây</h3><div id="recent"></div>
</section>
<section id="s2" style="display:none">
 <div class="grid"><div><input id="qfilter" placeholder="Lọc câu hỏi..." style="width:100%" oninput="renderQL()">
  <div class="ql" id="qlist"></div></div>
 <div id="qdetail"><p class="help">Chọn câu hỏi bên trái. Chạy <code>python scripts/labeling/pool_candidates.py</code> để tạo ứng viên.</p>
  <p class="help"><b>0</b> = không liên quan · <b>1</b> = có một phần bằng chứng hữu ích · <b>2</b> = đủ bằng chứng để trả lời.
  Phím tắt: <b>0/1/2</b> chấm passage đang chọn và chuyển tiếp, <b>J/K</b> hoặc mũi tên để di chuyển.</p></div></div>
</section>
</main>
<script>
const $=s=>document.querySelector(s);let ST=null,CUR=null,QL=[],QD=null;
const esc=s=>(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function api(u,b){const r=await fetch(u,b?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}:{});
 const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);return j}
const STOP=new Set('là của và gì nào có được những các trong cho với không thì bao nhiêu một này đó khi ai đâu thế như theo về từ bị do tại để hay hoặc mà'.split(' '));
function hl(text,q){let h=esc(text);const ws=[...new Set((q||'').toLowerCase().match(/[\p{L}\p{N}]+/gu)||[])].filter(w=>w.length>1&&!STOP.has(w));
 if(!ws.length)return h;const re=new RegExp('(?<![\\p{L}\\p{N}])('+ws.map(w=>w.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).join('|')+')(?![\\p{L}\\p{N}])','giu');
 return h.replace(re,'<mark>$1</mark>')}
function tab(n){for(const i of[1,2]){$('#s'+i).style.display=i==n?'':'none';$('#t'+i).className=i==n?'on':''}if(n==2)loadQL();}
async function stats(){ST=await api('/api/stats');$('#stat').textContent=`${ST.annotator} · ${ST.corpus_version} · ${ST.queries} câu hỏi · đã chấm ${ST.pairs_judged}/${ST.pairs_total} cặp`;
 if(!$('#dom').options.length){ST.domains.forEach(d=>$('#dom').add(new Option(d,d)));$('#qtype').add(new Option('— chọn dạng câu hỏi —',''));Object.entries(ST.types).forEach(([k,v])=>$('#qtype').add(new Option(k+' — '+v,k)))}
 let h='<table class="m"><tr><th></th>'+Object.keys(ST.types).map(t=>`<th>${t}</th>`).join('')+'<th>Tổng</th></tr>';
 for(const d of ST.domains){const r=ST.matrix[d]||{};h+=`<tr><th>${d}</th>`+Object.keys(ST.types).map(t=>`<td>${r[t]||0}</td>`).join('')+`<td><b>${Object.values(r).reduce((a,b)=>a+b,0)}</b></td></tr>`}
 $('#matrix').innerHTML=h+'</table>'}
function pcard(p,q,extra=''){return `<div class="meta">${esc(p.passage_id)} · ${esc(p.domain)} · <b>${esc(p.title)}</b>${p.section?' · '+esc(p.section):''}
 ${p.machine_translated?'<span class="badge mt">dịch máy</span>':''}${extra}</div><div class="txt">${hl(p.text,q)}</div>`}
async function randomP(){try{CUR=await api('/api/random_passage?domain='+$('#dom').value);
 $('#pview').innerHTML=`<div class="card" style="border:2px solid #2a6df4"><div style="font-weight:600;color:#2a6df4;margin-bottom:6px">ĐOẠN VĂN ĐỀ BÀI — câu hỏi của bạn phải được đoạn này trả lời</div>${pcard(CUR,'')}<p><button class="b" onclick="ctx('prev')">+ đoạn trước</button> <button class="b" onclick="ctx('next')">+ đoạn sau</button></p><div id="ctxbox"></div></div>`;$('#qtext').focus()}catch(e){alert(e.message)}}
async function ctx(which){const id=CUR[which+'_id'];if(!id)return;const p=await api('/api/passage?id='+encodeURIComponent(id));$('#ctxbox').insertAdjacentHTML(which=='prev'?'afterbegin':'beforeend',`<div class="ctx">${esc(p.text)}</div>`)}
const strip=t=>t.normalize('NFD').replace(/[̀-ͯ]/g,'').replace(/đ/g,'d').replace(/Đ/g,'D');
function noAccent(){const t=$('#qtext');t.value=strip(t.value);$('#qtype').value='no_diacritics'}
async function saveQ(){const noans=$('#noans').checked;if(!CUR&&!noans){$('#qmsg').innerHTML='<span class="err">Chưa chọn đoạn văn</span>';return}
 if(!$('#qtype').value){$('#qmsg').innerHTML='<span class="err">Chưa chọn dạng câu hỏi</span>';$('#qtype').focus();return}
 // Câu hỏi ít liên quan tới đoạn đề bài -> có thể viết lệch đề; hỏi lại (không chặn vì câu diễn đạt lại có thể ít từ chung).
 if(!noans){try{const c=await api('/api/check_query',{query:$('#qtext').value,source_passage_id:CUR.passage_id});
  if(c.warn&&!confirm('Câu hỏi có vẻ KHÔNG khớp với ĐOẠN VĂN ĐỀ BÀI (độ khớp '+c.coverage+').\n\nĐoạn văn: "'+CUR.title+'"\n\nBạn chắc chắn đoạn văn này trả lời được câu hỏi?\n(Bấm Cancel để sửa câu hỏi hoặc đổi đoạn khác.)'))return}catch(e){}}
 try{const q=await api('/api/queries',{query:$('#qtext').value,query_type:$('#qtype').value,has_answer:!noans,source_passage_id:noans?null:CUR.passage_id,domain:$('#dom').value,note:$('#qnote').value});
 $('#qmsg').textContent='Đã lưu '+q.query_id;$('#qtext').value='';$('#qnote').value='';$('#noans').checked=false;$('#qtype').value='';await stats();recent();randomP()}catch(e){$('#qmsg').innerHTML='<span class="err">'+esc(e.message)+'</span>'}}
async function recent(){QL=await api('/api/queries');$('#recent').innerHTML=QL.slice(-12).reverse().map(q=>`<div class="card ${q.status=='dropped'?'drop':''}"><div class="meta">${q.status=='dropped'?'<b style="color:#b00020;text-decoration:none">ĐÃ LOẠI BỎ — không dùng</b> · ':''}${q.query_id} · ${q.domain} · ${q.query_type}${q.has_answer?'':' · không có đáp án'}${q.source_title?' · đoạn nguồn: <b>'+esc(q.source_title)+'</b>':''}</div>${esc(q.query)}
 <span style="float:right">${q.status=='dropped'?`<button class="b" title="Chỉ bấm nếu đã loại bỏ nhầm" onclick="if(confirm('Khôi phục câu đã loại bỏ? Chỉ làm vậy nếu bạn loại bỏ nhầm.'))setStatus('${q.query_id}','active')">Khôi phục</button>`:`<button class="b" onclick="editQ('${q.query_id}')">Sửa</button> <button class="b" onclick="setStatus('${q.query_id}','dropped')">Loại bỏ</button>`}</span></div>`).join('')}
async function setStatus(id,s){try{await api('/api/query_update',{query_id:id,status:s});recent();stats();loadQL()}catch(e){alert(e.message)}}
async function editQ(id){const q=QL.find(x=>x.query_id==id);const t=prompt('Sửa câu hỏi',q.query);if(t==null)return;
 const codes=Object.keys(ST.types);const ty=prompt('Dạng câu hỏi — gõ một trong: '+codes.join(', '),q.query_type);if(ty==null)return;
 if(!codes.includes(ty.trim())){alert('Dạng không hợp lệ: '+ty);return}
 try{await api('/api/query_update',{query_id:id,query:t,query_type:ty.trim()});recent();stats()}catch(e){alert(e.message)}}
async function loadQL(){QL=await api('/api/queries');renderQL()}
function renderQL(){const f=$('#qfilter').value.toLowerCase();$('#qlist').innerHTML=QL.filter(q=>!f||(q.query_id+' '+q.query+' '+q.domain+' '+q.query_type).toLowerCase().includes(f)).map(q=>{
 const c=q.status=='dropped'?'drop':q.pool_size&&q.judged==q.pool_size?(q.positives?'done':'err'):q.judged?'part':'';
 return `<div class="qi ${QD&&QD.query.query_id==q.query_id?'on':''}" onclick="openQ('${q.query_id}')"><span class="${c}">${q.query_id} [${q.judged}/${q.pool_size}${q.positives?' ✓'+q.positives:''}]</span> ${esc(q.query)}</div>`}).join('')}
async function openQ(id){QD=await api('/api/query?id='+id);renderQD();renderQL();const first=[...document.querySelectorAll('#qdetail .cand')].find(e=>e.dataset.rel==='')||document.querySelector('#qdetail .cand');first&&first.focus()}
async function dropFromJudge(id){if(!confirm('Loại bỏ câu hỏi '+id+' (sai, tối nghĩa hoặc đoạn văn không trả lời được)?\nCâu bị loại sẽ không được dùng để đánh giá.'))return;
 try{await api('/api/query_update',{query_id:id,status:'dropped'});QD=null;$('#qdetail').innerHTML='<p class="help">Đã loại bỏ '+id+'. Chọn câu khác bên trái.</p>';loadQL();stats()}catch(e){alert(e.message)}}
function renderQD(){const q=QD.query;$('#qdetail').innerHTML=`<div class="card"><span style="float:right">${q.status=='dropped'?'<b class="err">ĐÃ LOẠI BỎ</b>':`<button class="b" title="Câu hỏi sai/tối nghĩa" onclick="dropFromJudge('${q.query_id}')">Loại bỏ câu hỏi này</button>`}</span><div class="meta">${q.query_id} · ${q.domain} · ${q.query_type}${q.has_answer?'':' · <b>không có đáp án</b>'}</div><h3 style="margin:4px 0">${esc(q.query)}</h3>
 <div class="meta">${QD.candidates.filter(c=>c.relevance!=null).length}/${QD.candidates.length} đã chấm</div></div>`+
 (QD.candidates.length?'':'<p class="err">Câu hỏi chưa có pool — chạy scripts/labeling/pool_candidates.py</p>')+
 QD.candidates.map((c,i)=>`<div class="card cand" tabindex="0" data-i="${i}" data-rel="${c.relevance??''}">${pcard(c,q.query,c.manual?'<span class="badge">thêm thủ công</span>':'')}
 <p class="rel">${[0,1,2].map(r=>`<button class="b ${c.relevance===r?'sel'+r:''}" onclick="judge(${i},${r})">${r}</button>`).join(' ')}
 <input placeholder="ghi chú" size="40" value="${esc(c.note||'')}" id="note${i}"> ${c.prev_id?`<button class="b" onclick="ctxQ(${i},'prev')">+ trước</button>`:''} ${c.next_id?`<button class="b" onclick="ctxQ(${i},'next')">+ sau</button>`:''}</p><div id="cx${i}"></div></div>`).join('')+
 `<div class="card"><b>Tìm thêm passage liên quan ngoài pool</b> (BM25): <input id="sq" size="50" value="${esc(q.query)}"> <button class="b" onclick="searchMore()">Tìm</button><div id="sres"></div></div>`}
async function ctxQ(i,which){const c=QD.candidates[i];const p=await api('/api/passage?id='+encodeURIComponent(c[which+'_id']));$('#cx'+i).insertAdjacentHTML(which=='prev'?'afterbegin':'beforeend',`<div class="ctx">${esc(p.text)}</div>`)}
async function judge(i,r){const c=QD.candidates[i];try{await api('/api/judge',{query_id:QD.query.query_id,passage_id:c.passage_id,relevance:r,note:$('#note'+i).value});
 c.relevance=r;c.note=$('#note'+i).value;const el=document.querySelector(`.cand[data-i="${i}"]`);el.dataset.rel=r;
 el.querySelectorAll('.rel button').forEach((b,k)=>b.className='b '+(k===r?'sel'+r:''));stats();const q=QL.find(x=>x.query_id==QD.query.query_id);
 if(q){q.judged=QD.candidates.filter(x=>x.relevance!=null).length;q.positives=QD.candidates.filter(x=>x.relevance>0).length;renderQL()}
 const nx=document.querySelector(`.cand[data-i="${i+1}"]`);if(nx)nx.focus()}catch(e){alert(e.message)}}
async function searchMore(){const res=await api('/api/search?k=10&q='+encodeURIComponent($('#sq').value));const inPool=new Set(QD.candidates.map(c=>c.passage_id));
 $('#sres').innerHTML=res.map(p=>`<div class="card">${pcard(p,QD.query.query)}<p>${inPool.has(p.passage_id)?'<i>đã có trong pool</i>':`<button class="b" onclick="addPool('${p.passage_id}')">Thêm vào pool</button>`}</p></div>`).join('')}
async function addPool(pid){try{await api('/api/pool_add',{query_id:QD.query.query_id,passage_id:pid});await openQ(QD.query.query_id);loadQL();stats()}catch(e){alert(e.message)}}
document.addEventListener('keydown',e=>{const a=document.activeElement;
 if($('#s1').style.display!='none'){if(e.ctrlKey&&e.key=='Enter')saveQ();else if(e.key=='r'&&a.tagName!='TEXTAREA'&&a.tagName!='INPUT')randomP();return}
 if(!a.classList.contains('cand'))return;const i=+a.dataset.i;
 if(['0','1','2'].includes(e.key)){e.preventDefault();judge(i,+e.key)}
 else if(e.key=='j'||e.key=='ArrowDown'){e.preventDefault();const n=document.querySelector(`.cand[data-i="${i+1}"]`);n&&n.focus()}
 else if(e.key=='k'||e.key=='ArrowUp'){e.preventDefault();const n=document.querySelector(`.cand[data-i="${i-1}"]`);n&&n.focus()}});
stats().then(recent);
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotator', default='A1', help='Mã người gán nhãn (A1, A2...)')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--audit', default=None,
                        help='Chế độ kiểm tra mẫu: đường dẫn data/eval/audit_sample.json (tạo bằng make_audit_sample.py)')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,20}', args.annotator):
        parser.error('annotator chỉ gồm chữ, số, _ hoặc -')
    if args.audit and args.annotator == 'A1':
        parser.error('Kiểm tra mẫu phải dùng mã người chấm khác A1 (nhãn tự động), vd. --annotator A2')
    state = State(args.annotator, args.audit)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(state))
    print(f'Sẵn sàng: http://127.0.0.1:{args.port}  (annotator={args.annotator}, Ctrl+C để dừng)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
