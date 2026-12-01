"""Dry-run by default; --apply backs up and repairs known boilerplate only."""
import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UI = re.compile(r'Sử\s+dụng\s+bộ\s+sưu\s+tập\s+để\s+sắp\s+xếp\s+ngăn\s+nắp\s+các\s+trang\s+Lưu\s+và\s+phân\s+loại\s+nội\s+dung\s+dựa\s+trên\s+lựa\s+chọn\s+ưu\s+tiên\s+của\s+bạn\.?', re.I)
ARCHIVE = re.compile(r'\s+Lưu\s+trữ\s+ngày\s+24\s+tháng\s+6\s+năm\s+2015\s+tại\s+Wayback\s+Machine', re.I)
EARTH_ID = 'GEN_WIKI_7FDE95DA3791'
IT_IDS = ['SET_UP','INTRODUCTION','STRINGS','LISTS','SORTING','DICT_FILES','REGULAR_EXPRESSIONS','UTILITIES']


def plan(root):
    raw = root / 'data' / 'raw'
    targets = [(raw/'it'/f'IT_GOOGLE_{i}.json', 'it') for i in IT_IDS]
    targets.append((raw/'general'/f'{EARTH_ID}.json', 'general'))
    updates = []
    for path, domain in targets:
        d = json.loads(path.read_text(encoding='utf-8-sig'))
        if d['doc_id'] != path.stem or d['domain'] != domain:
            raise ValueError(f'ID/domain mismatch: {path}')
        old_title, old_text = d['title'], d['text']
        if domain == 'it':
            d['title'], n_title = UI.subn('', old_title)
            d['title'] = ' '.join(d['title'].split())
            d['text'], n_text = UI.subn('', old_text)
            d['text'] = d['text'].strip()
        else:
            n_title = 0
            d['text'], n_text = ARCHIVE.subn('', old_text)
        if not d['title'] or len(d['text']) < 400:
            raise ValueError(f'Unexpected empty/short content: {path}')
        print(f'{d["doc_id"]}: title_matches={n_title}, text_matches={n_text}, words={len(old_text.split())}->{len(d["text"].split())}')
        if d['title'] != old_title or d['text'] != old_text:
            updates.append((path, d))
    return updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    for name in ('queries.jsonl', 'qrels.jsonl'):
        p = ROOT/'data'/'eval'/name
        if p.exists() and p.read_text(encoding='utf-8-sig').strip():
            raise SystemExit(f'STOP: {name} is not empty. Review labels before rebuilding.')
    updates = plan(ROOT)
    print(f'Files to change: {len(updates)}')
    if not args.apply:
        print('DRY RUN: no files changed. Use --apply after reviewing.')
        return
    if not updates:
        print('No changes needed.')
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = ROOT/f'backup_multidomain_pilot_it_v1_{stamp}'
    backup.mkdir()
    for name in ('raw','processed','eval'):
        src = ROOT/'data'/name
        if src.is_dir():
            shutil.copytree(src, backup/name)
    print(f'Backup: {backup}')
    for path, data in updates:
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        tmp.replace(path)
    print('DONE. Update corpus_version, rebuild and audit. Metadata and IDs preserved.')

if __name__ == '__main__':
    main()
