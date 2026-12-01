"""Thu thap them 1 tai lieu EDU-03 sau khi bai 'Thang diem' qua ngan.

Save as scripts/collect/collect_edu03_missing.py in rag_vi_starter.
Reuses scripts/collect/collect_wiki_edu03.py to keep metadata and licensing consistent.
Existing data is never modified or overwritten.
"""
import argparse
import json
import time
from pathlib import Path

import requests
from collect_wiki_edu03 import (
    OUT, SNAP, PREFIX, NOISE, document_id, get_page, prepare,
)

# Alternatives relevant to testing/assessment, in priority order.
# The program verifies real page content; do not assume any will pass.
CANDIDATES = [
    'Đánh giá tư duy',
    'Kỳ thi tuyển sinh đại học và cao đẳng (Việt Nam)',
    'Kỳ thi tuyển sinh đại học và cao đẳng tại Việt Nam',
]
MIN_WORDS = 250
TARGET_BATCH = 10


def count_batch():
    return len(list(OUT.glob(PREFIX + '*.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved', action='store_true',
                        help='Confirm Wikimedia source reuse terms have been reviewed')
    parser.add_argument('--user-agent', required=True,
                        help='Descriptive User-Agent with a real contact email or URL')
    args = parser.parse_args()
    if not args.approved:
        parser.error('Review source reuse terms and supply --approved')
    if len(args.user_agent) < 15 or ('@' not in args.user_agent and 'https://' not in args.user_agent):
        parser.error('User-Agent must include a contact email or URL')

    OUT.mkdir(parents=True, exist_ok=True)
    SNAP.mkdir(parents=True, exist_ok=True)
    before = count_batch()
    if before >= TARGET_BATCH:
        print(f'EDU-03 already has {before} documents; no changes made.')
        return
    if before != TARGET_BATCH - 1:
        print(f'STOP: found {before} EDU-03 documents, expected 9. Review the folder before continuing.')
        return

    # Check duplicates across all education documents, not only the current batch.
    existing_titles = set()
    for path in OUT.glob('*.json'):
        try:
            d = json.loads(path.read_text(encoding='utf-8'))
            existing_titles.add(str(d.get('title', '')).casefold())
        except (OSError, ValueError) as exc:
            print(f'STOP: cannot read existing JSON {path}: {exc}')
            return

    with requests.Session() as session:
        session.headers.update({'User-Agent': args.user_agent, 'Accept': 'application/json'})
        for title in CANDIDATES:
            destination = OUT / (document_id(title) + '.json')
            if title.casefold() in existing_titles or destination.exists():
                print('SKIP already collected:', title)
                continue
            try:
                payload = get_page(session, title)
                doc, html = prepare(payload, title, session)
                words = len(doc['text'].split())
                if words < MIN_WORDS:
                    print(f'REVIEW candidate {title}: only {words} words (<{MIN_WORDS}); trying next')
                    continue
                if doc['title'].casefold() in existing_titles:
                    print('REVIEW duplicate canonical title:', doc['title'])
                    continue

                # Ensure reproducibility: store source snapshot, exact revision, and SHA.
                snapshot = SNAP / f'{document_id(title)}_{doc["source_revision"]}.html'
                if snapshot.exists():
                    if snapshot.read_bytes() != html.encode('utf-8'):
                        print('STOP: existing snapshot differs for', title)
                        return
                else:
                    with snapshot.open('xb') as stream:
                        stream.write(html.encode('utf-8'))

                with destination.open('x', encoding='utf-8') as stream:
                    json.dump(doc, stream, ensure_ascii=False, indent=2)
                print('OK:', doc['title'], '->', destination.name, '|', words, 'words')
                markers = sorted(set(NOISE.findall(doc['text'])))
                if markers:
                    print('REVIEW quality:', doc['title'], '| markers:', markers)
                print('EDU-03 total:', count_batch(), '/ 10')
                print('Education total:', len(list(OUT.glob('*.json'))))
                return
            except (requests.RequestException, ValueError, OSError) as exc:
                print('REVIEW candidate:', title, '|', exc)
            except RuntimeError as exc:
                print('STOP network/API:', exc)
                return
            finally:
                time.sleep(1.5)

    print('STOP: no replacement passed validation. Existing files were not modified.')
    print('EDU-03 total:', count_batch(), '/ 10')


if __name__ == '__main__':
    main()
