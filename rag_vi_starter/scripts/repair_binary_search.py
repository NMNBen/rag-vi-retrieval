"""Remove the confirmed bibliography tail from one DSA article; dry run by default."""
import argparse
import json
import re
import shutil
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_ID = 'IT_WIKI_DSA_540469934009'
HEADING = 'ghi chú và tham khảo'

def heading(line):
    return unicodedata.normalize('NFC', line).strip().casefold().rstrip(':').strip()

def plan(text):
    lines = text.splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if heading(line) == HEADING]
    if not hits:
        return None
    if len(hits) != 1:
        raise ValueError('Ambiguous bibliography heading; review manually')
    i = hits[0]
    before, tail = ''.join(lines[:i]).rstrip(), ''.join(lines[i:])
    if len(before) < 400 or len(before.split()) < 0.8 * len(text.split()):
        raise ValueError('Unexpectedly large deletion; review manually')
    if not all(x in {heading(line) for line in lines[i:]} for x in ('ghi chú', 'chú thích')) or not re.search(r'\bISBN\b', tail):
        raise ValueError('Bibliography evidence does not match the supplied log')
    if 'CFArrayBSearchValues' not in before or 'bsearch' not in before:
        raise ValueError('Expected final technical content missing; review manually')
    return before, tail

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    for name in ('queries.jsonl', 'qrels.jsonl'):
        p = ROOT/'data'/'eval'/name
        if p.exists() and p.read_text(encoding='utf-8-sig').strip():
            raise SystemExit(f'STOP: {name} is not empty; review labels first.')
    path = ROOT/'data'/'raw'/'it'/(DOC_ID+'.json')
    doc = json.loads(path.read_text(encoding='utf-8-sig'))
    if doc.get('doc_id') != DOC_ID or doc.get('domain') != 'it' or doc.get('title') != 'Tìm kiếm nhị phân':
        raise SystemExit('STOP: unexpected document identity')
    old = doc['text']
    result = plan(old)
    if result is None:
        print('No matching heading. No files changed; confirm article is already clean or inspect manually.')
        return
    new, tail = result
    print('Document:', DOC_ID)
    print('Words:', len(old.split()), '->', len(new.split()))
    print('Retained ending:', new[-450:])
    print('Removed beginning:', tail[:500])
    print('Removed words:', len(tail.split()))
    if not args.apply:
        print('DRY RUN: no files changed. Review and use --apply.')
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = ROOT/f'backup_binary_search_{stamp}'
    backup.mkdir()
    shutil.copy2(path, backup/path.name)
    for name in ('processed', 'eval'):
        src = ROOT/'data'/name
        if src.is_dir():
            shutil.copytree(src, backup/name)
    doc['text'] = new
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)
    print('Backup:', backup)
    print('DONE: raw text updated; ID and other metadata preserved. Rebuild corpus.')

if __name__ == '__main__':
    main()
