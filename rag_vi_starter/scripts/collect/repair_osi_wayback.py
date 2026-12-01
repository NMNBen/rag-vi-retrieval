"""Fix one confirmed Wayback Machine inline archive note in the Vietnamese OSI article.

Run from project root:
    python scripts/collect/repair_osi_wayback.py           # dry run
    python scripts/collect/repair_osi_wayback.py --apply   # backup and fix

Only edits data/raw/it/IT_WIKI_NET_470B62D9C3AC.json. Keeps its metadata and
original HTML snapshot; processed corpus is rebuilt separately.
"""
import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC_ID = 'IT_WIKI_NET_470B62D9C3AC'
ARTICLE_TITLE = 'Mô hình OSI'
# Target only the confirmed inline archive reference, not valid OSI content.
ARCHIVE_NOTE = re.compile(
    r'Lưu\s+trữ\s+ngày\s+19\s+tháng\s+10\s+năm\s+2006\s+tại\s+Wayback\s+Machine',
    re.IGNORECASE,
)


def plan(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Document text is missing or empty')
    matches = list(ARCHIVE_NOTE.finditer(text))
    if not matches:
        if 'Wayback Machine' not in text:
            return None
        raise ValueError('Wayback Machine still exists, but does not match the verified archive note; review manually')
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one archive note; found {len(matches)}. Review manually')
    m = matches[0]
    context = text[max(0, m.start()-220):min(len(text), m.end()+160)]
    if not ('Dick Lewis' in context and 'James Bond' in context and 'để minh họa' in context):
        raise ValueError('Unexpected archive note context; review manually')
    # Join only the two fragments around the removed note, leave all other text untouched.
    cleaned = text[:m.start()].rstrip(' ') + ' ' + text[m.end():].lstrip(' ')
    if len(cleaned) < 400 or len(cleaned.split()) < .98 * len(text.split()):
        raise ValueError('Unexpectedly large reduction; review manually')
    if not all(fragment in cleaned for fragment in ('Dick Lewis', 'James Bond', 'để minh họa', 'Những câu dễ nhớ')):
        raise ValueError('Expected educational content is missing')
    return cleaned, m.group(), context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Actually update the source JSON after backing it up')
    args = parser.parse_args()
    path = ROOT / 'data' / 'raw' / 'it' / (DOC_ID + '.json')
    if not path.is_file():
        raise SystemExit(f'STOP: source JSON not found: {path}')
    doc = json.loads(path.read_text(encoding='utf-8-sig'))
    if doc.get('doc_id') != DOC_ID or doc.get('title') != ARTICLE_TITLE or doc.get('domain') != 'it':
        raise SystemExit('STOP: unexpected document ID, title or domain')
    result = plan(doc.get('text'))
    if result is None:
        print('Already clean: archive note and Wayback Machine not found; no changes.')
        return
    cleaned, removed, context = result
    print('Document:', DOC_ID)
    print('Words:', len(doc['text'].split()), '->', len(cleaned.split()))
    print('Removed:', repr(removed))
    print('Context before:', context)
    print('Context after:', cleaned[max(0, cleaned.find('Dick Lewis')):cleaned.find('Dick Lewis')+230])
    if not args.apply:
        print('DRY RUN: no files changed. To save, rerun with --apply.')
        return
    # Do not silently change a dataset for which labels have already been collected.
    for name in ('queries.jsonl', 'qrels.jsonl'):
        evaluation = ROOT/'data'/'eval'/name
        if evaluation.exists() and evaluation.read_text(encoding='utf-8-sig').strip():
            raise SystemExit(f'STOP: {name} is not empty. Review the impact on evaluation labels first.')
    backup_dir = ROOT/'backups'/'osi_wayback'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(path, backup_dir/path.name)
    doc['text'] = cleaned
    temp_path = path.with_suffix('.tmp')
    temp_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temp_path.replace(path)
    print('Backup:', backup_dir/path.name)
    print('DONE: source JSON updated. Rebuild corpus to update passages.')


if __name__ == '__main__':
    main()
