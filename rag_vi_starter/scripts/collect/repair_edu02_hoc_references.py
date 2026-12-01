"""Safely remove only the verified trailing 'Sách tham khảo' section of the
Vietnamese Wikipedia article 'Học' in EDU-02.

Run from the rag_vi_starter project root:
    python scripts/collect/repair_edu02_hoc_references.py
    python scripts/collect/repair_edu02_hoc_references.py --apply

Dry run is the default. The source JSON is backed up before an edit.
The HTML source snapshot and all metadata are preserved. Rebuild the
processed corpus after applying.
"""

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC_ID = 'EDU_WIKI_METHOD_9B90F0FEE88A'
TITLE = 'Học'
HEADING = re.compile(r'(?mi)^[ \t]*Sách[ \t]+tham[ \t]+khảo[ \t]*:?[ \t]*$')


def make_plan(source):
    if not isinstance(source, str) or len(source.split()) < 1000:
        raise ValueError('Unexpectedly short or missing document text; stop for review.')

    matches = list(HEADING.finditer(source))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one standalone "Sách tham khảo" heading; found {len(matches)}. No changes.')

    match = matches[0]
    keep = source[:match.start()].rstrip()
    discard = source[match.start():]

    # Require the bibliography signatures found in the supplied terminal output.
    if not all(marker in discard for marker in ('Rogers, Carl', 'ISBN', 'Holt, John')):
        raise ValueError('Unexpected reference section content; stop for manual inspection.')
    if any(marker in keep for marker in ('ISBN', 'Truy cập ngày')):
        raise ValueError('Citation markers also occur before the bibliography; stop for manual inspection.')
    if len(keep.split()) < 1000 or len(discard.split()) > 0.18 * len(source.split()):
        raise ValueError('Unexpected size of section to remove; stop for manual inspection.')
    if 'Học ăn, học nói, học gói, học mở' not in keep:
        raise ValueError('Expected ending proverbs are not preserved; stop for manual inspection.')
    if 'Rogers, Carl' in keep or 'Sách tham khảo' in keep[-100:]:
        raise ValueError('Bibliography appears not to be fully separated; stop.')
    return keep, discard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Back up and save repaired source JSON')
    args = parser.parse_args()

    path = ROOT / 'data' / 'raw' / 'education' / f'{DOC_ID}.json'
    if not path.is_file():
        raise SystemExit(f'STOP: source JSON not found: {path}')
    record = json.loads(path.read_text(encoding='utf-8-sig'))
    expected = {'doc_id': DOC_ID, 'title': TITLE, 'domain': 'education'}
    if any(record.get(k) != v for k, v in expected.items()):
        raise SystemExit('STOP: unexpected doc_id/title/domain; source was not modified.')

    try:
        result = make_plan(record.get('text'))
    except ValueError as e:
        raise SystemExit(f'STOP: {e}')
    cleaned, removed = result
    print('Document:', DOC_ID)
    print('Words:', len(record['text'].split()), '->', len(cleaned.split()))
    print('Content kept (last 400 chars):\n', cleaned[-400:])
    print('Content removed (first 600 chars):\n', removed[:600])
    print('Removed section word count:', len(removed.split()))

    if not args.apply:
        print('DRY RUN: no files changed. If correct, rerun with --apply.')
        return

    # Protect evaluation labels against inadvertent changes to passage numbering.
    for filename in ('queries.jsonl', 'qrels.jsonl'):
        file = ROOT / 'data' / 'eval' / filename
        if file.is_file() and file.read_text(encoding='utf-8-sig').strip():
            raise SystemExit(f'STOP: {filename} is nonempty; review label impact first.')

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = ROOT / 'backups' / 'edu02_hoc_references' / stamp
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copy2(path, backup / path.name)
    record['text'] = cleaned
    temp = path.with_suffix('.tmp')
    try:
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()
    print('Backup:', backup / path.name)
    print('DONE: source JSON repaired. Rebuild the corpus to refresh passages.')


if __name__ == '__main__':
    main()
