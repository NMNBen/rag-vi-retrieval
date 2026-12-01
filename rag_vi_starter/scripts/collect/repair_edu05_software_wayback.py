"""Fix exactly one confirmed inline Wayback archive note in EDU-05.

Put this file in rag_vi_starter/scripts/, then run from project root:
    python scripts/collect/repair_edu05_software_wayback.py
    python scripts/collect/repair_edu05_software_wayback.py --apply

The default run is a dry run. Only the text of the identified source JSON is
updated, after an automatic backup. Its metadata and HTML snapshot are kept.
"""

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC_ID = 'EDU_WIKI_HIGHER_4A93ADE85A1F'
TITLE = 'Phần mềm giáo dục'
NOTE = re.compile(
    r'Lưu\s+trữ\s+ngày\s+6\s+tháng\s+7\s+năm\s+2013\s+tại\s+Wayback\s+Machine',
    re.IGNORECASE,
)


def prepare_cleaned(text):
    if not isinstance(text, str) or len(text.split()) < 500:
        raise ValueError('Document text is missing or unexpectedly short.')
    matches = list(NOTE.finditer(text))
    if not matches:
        if 'Wayback Machine' not in text:
            return None  # Already cleaned; repeated execution is harmless.
        raise ValueError('Wayback Machine occurs, but the exact verified note was not found.')
    if len(matches) != 1:
        raise ValueError(f'Expected one matching archive note, found {len(matches)}.')
    m = matches[0]
    before_context = text[max(0, m.start() - 190):m.start()]
    after_context = text[m.end():m.end() + 180]
    if ('April Kung' not in before_context or
            'The Case for Educational Software in the Life Sciences' not in before_context or
            'Medical and healthcare educational software' not in after_context):
        raise ValueError('Unexpected context around archive note; do not modify automatically.')
    cleaned = text[:m.start()].rstrip() + ' ' + text[m.end():].lstrip()
    if len(cleaned.split()) < .98 * len(text.split()):
        raise ValueError('More content would be removed than expected.')
    for phrase in ('The Case for Educational Software in the Life Sciences',
                   'Medical and healthcare educational software', 'Các sản phẩm và các nhà cung cấp'):
        if phrase not in cleaned:
            raise ValueError(f'Expected content missing after cleaning: {phrase}')
    if 'Wayback Machine' in cleaned:
        raise ValueError('Another Wayback Machine marker remains; review manually.')
    return cleaned, m.group(0), before_context, after_context


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--apply', action='store_true', help='Back up source JSON, then apply the fix')
    args = ap.parse_args()
    path = ROOT / 'data' / 'raw' / 'education' / f'{DOC_ID}.json'
    if not path.is_file():
        raise SystemExit(f'STOP: source JSON not found: {path}')
    record = json.loads(path.read_text(encoding='utf-8-sig'))
    expected = {'doc_id': DOC_ID, 'title': TITLE, 'domain': 'education', 'collection_batch': 'EDU-05'}
    if any(record.get(k) != v for k, v in expected.items()):
        raise SystemExit('STOP: source metadata does not match expected document.')

    try:
        result = prepare_cleaned(record.get('text'))
    except ValueError as exc:
        raise SystemExit(f'STOP: {exc}')
    if result is None:
        print('Already clean: this archive note is absent. No changes made.')
        return
    cleaned, removed, before, after = result
    print('Document:', DOC_ID)
    print('Words:', len(record['text'].split()), '->', len(cleaned.split()))
    print('Removed:', repr(removed))
    print('Context before:', (before + removed + after)[:460])
    print('Context after:', (before + after)[:390])
    if not args.apply:
        print('DRY RUN: no files changed. If correct, rerun with --apply.')
        return

    # Passage IDs and offsets can change after rebuilding: protect nonempty gold labels.
    for filename in ('queries.jsonl', 'qrels.jsonl'):
        eval_path = ROOT / 'data' / 'eval' / filename
        if eval_path.is_file() and eval_path.read_text(encoding='utf-8-sig').strip():
            raise SystemExit(f'STOP: {filename} is not empty. Review evaluation labels before editing.')

    backup_dir = (ROOT / 'backups' / 'edu05_software_wayback' /
                  datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    backup_dir.mkdir(parents=True, exist_ok=False)
    backup = backup_dir / path.name
    shutil.copy2(path, backup)
    record['text'] = cleaned
    tmp = path.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    print('Backup:', backup)
    print('DONE: source JSON updated. Rebuild corpus to refresh passages.')


if __name__ == '__main__':
    main()
