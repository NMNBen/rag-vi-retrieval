"""Safely add legal metadata pass-through to scripts/corpus/build_corpus.py.

Dry run by default. Use --apply after reviewing; creates timestamped backup.
Does not change chunk size or chunk text. Refuses unfamiliar file layouts.
"""
import argparse
import ast
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / 'scripts' / 'build_corpus.py'
FIELDS = ('document_number', 'issued_date', 'effective_date_published',
          'document_type', 'issuing_authority', 'legal_status', 'amendment_status',
          'legal_as_of_date', 'source_pdf_url')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply', action='store_true')
    args = p.parse_args()
    if not TARGET.is_file():
        p.error('Target missing: ' + str(TARGET))
    data = TARGET.read_text(encoding='utf-8')
    if 'LAW_FIELDS =' in data:
        print('Already patched: LAW_FIELDS found. No changes.'); return
    marker1 = "DOMAINS = {'education', 'it', 'law', 'general'}\n"
    marker2 = "            'sha256_text': hashlib.sha256(clean.encode('utf-8')).hexdigest()\n"
    marker3 = "            'text': ' '.join(sample)\n"
    for marker in (marker1, marker2, marker3):
        if data.count(marker) != 1:
            p.error('Unexpected build_corpus.py layout (marker occurrence count differs). No changes.')
    header = 'LAW_FIELDS = ' + repr(FIELDS) + '\n'
    changed = data.replace(marker1, marker1 + header, 1)
    changed = changed.replace(marker2,
        marker2.rstrip('\n') + ",\n            **({key: meta.get(key) for key in LAW_FIELDS} if domain == 'law' else {})\n", 1)
    changed = changed.replace(marker3,
        marker3.rstrip('\n') + ",\n            **({key: doc.get(key) for key in LAW_FIELDS} if doc['domain'] == 'law' else {})\n", 1)
    ast.parse(changed, str(TARGET))
    print('Target:', TARGET)
    print('Pass-through fields:', ', '.join(FIELDS))
    print('Corpus chunking/text untouched.')
    if not args.apply:
        print('DRY RUN: no files changed. Run with --apply after review.')
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = ROOT / 'backups' / 'law_metadata_patch' / stamp
    folder.mkdir(parents=True, exist_ok=False)
    backup = folder / 'build_corpus.py'
    backup.write_text(data, encoding='utf-8')
    TARGET.write_text(changed, encoding='utf-8')
    print('Backup:', backup)
    print('DONE: metadata now propagates for law documents and law passages.')

if __name__ == '__main__': main()
