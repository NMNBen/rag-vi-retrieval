"""Gắn cờ `machine_translated` cho tài liệu Google (ML Crash Course, Python Class).

Bằng chứng lấy từ chính snapshot HTML đã lưu: trang Google for Developers nhúng
`"language": {"machineTranslated": "True", ...}` khi bản tiếng Việt là bản dịch máy.
Script chỉ thêm/cập nhật 3 trường metadata trong raw JSON, không đổi `text`.
Chạy lại nhiều lần vẫn cho cùng kết quả (idempotent).
"""
import html
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
RAW_IT = ROOT / 'data' / 'raw' / 'it'
SNAPSHOT_DIRS = [ROOT / 'source_snapshots' / 'google_ml', ROOT / 'source_snapshots' / 'google_python']
FLAG = re.compile(r'"machineTranslated"\s*:\s*"(True|False)"')


def detect_html(page):
    """True/False theo cờ của trang; None nếu không có hoặc mâu thuẫn (cần người kiểm tra)."""
    found = set(FLAG.findall(html.unescape(page)))
    if len(found) != 1:
        return None
    return found.pop() == 'True'


def detect(snapshot):
    return detect_html(snapshot.read_text(encoding='utf-8', errors='replace'))


def main():
    summary = {True: [], False: [], None: []}
    for folder in SNAPSHOT_DIRS:
        for snapshot in sorted(folder.glob('*.html')):
            raw_path = RAW_IT / f'{snapshot.stem}.json'
            if not raw_path.exists():
                print('SKIP (không có raw JSON):', snapshot.name)
                continue
            flag = detect(snapshot)
            record = json.loads(raw_path.read_text(encoding='utf-8'))
            record['machine_translated'] = flag
            record['machine_translation_evidence'] = (
                f'source_snapshots/{folder.name}/{snapshot.name}: language.machineTranslated={flag}'
                if flag is not None else 'Không xác định được từ snapshot; cần kiểm tra thủ công')
            record['translation_note'] = (
                'Bản dịch máy của Google; thuật ngữ có thể sai/không nhất quán '
                '(vd. accuracy và precision cùng dịch là "độ chính xác"). Không dùng làm chuẩn thuật ngữ khi viết câu hỏi.'
                if flag else None)
            raw_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            summary[flag].append(record['doc_id'])
    print('Dịch máy      :', len(summary[True]))
    print('Không dịch máy:', len(summary[False]), summary[False])
    print('Không xác định:', len(summary[None]), summary[None])


if __name__ == '__main__':
    main()
