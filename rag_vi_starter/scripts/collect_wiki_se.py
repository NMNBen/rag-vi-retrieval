"""Collect 6 Vietnamese Wikipedia software engineering articles in scripts/. No overwrite."""
import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup
from collect_viwiki import html_to_text

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'raw' / 'it'
SNAP = ROOT / 'source_snapshots' / 'wiki_se'
TITLES = ['Công nghệ phần mềm', 'Mô hình thác nước', 'Phát triển phần mềm linh hoạt', 'Thử nghiệm phần mềm', 'Ngôn ngữ mô hình hóa thống nhất', 'Git (phần mềm)']

def get_page(session, title):
    url = 'https://vi.wikipedia.org/w/rest.php/v1/page/' + quote(title.replace(' ', '_'), safe='') + '/with_html'
    # Bounded retry for temporary errors; stop the run if server keeps rate-limiting.
    for attempt in range(3):
        try:
            r = session.get(url, timeout=30)
        except requests.RequestException as exc:
            print('NETWORK:', title, exc)
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 503):
            if attempt == 2:
                raise RuntimeError(f'HTTP {r.status_code}: stop, retry later')
            delay = r.headers.get('Retry-After', '')
            if delay and (not delay.isdigit() or int(delay) > 60):
                raise RuntimeError(f'HTTP {r.status_code}: Retry-After={delay}; stop, retry later')
            time.sleep(max(2, int(delay)) if delay.isdigit() else 2 ** (attempt+1))
            continue
        r.raise_for_status()
        return r.json()
    return None

def verify_article(session, canonical, revision):
    """Resolve suspicious HTML using the actual MediaWiki page property."""
    time.sleep(1.5)
    r = session.get('https://vi.wikipedia.org/w/api.php', params={
        'action': 'query', 'prop': 'info|pageprops',
        'ppprop': 'disambiguation', 'titles': canonical,
        'format': 'json', 'formatversion': 2,
    }, timeout=30)
    if r.status_code in (429, 503):
        raise RuntimeError(f'HTTP {r.status_code}: stop, retry later')
    r.raise_for_status()
    result = r.json()
    pages = result.get('query', {}).get('pages', [])
    if 'error' in result or len(pages) != 1:
        raise ValueError('Cannot verify page properties; review source')
    page = pages[0]
    if ('missing' in page or 'invalid' in page or page.get('ns') != 0
            or page.get('title') != canonical.replace('_', ' ')):
        raise ValueError('Unexpected page identity; review source')
    if str(page.get('lastrevid')) != str(revision):
        raise ValueError('Revision changed; retry later')
    if 'disambiguation' in page.get('pageprops', {}):
        raise ValueError('Confirmed disambiguation page; review source')
    print('VERIFIED article:', canonical, '| revision:', revision)


def prepare(payload, title, session=None):
    html = payload.get('html') or ''
    canonical = payload.get('title') or title
    revision = (payload.get('latest') or {}).get('id')
    license = payload.get('license') or {}
    license_url = license.get('url') or ''
    if not revision or 'creativecommons.org/licenses/by-sa/' not in license_url:
        raise ValueError('Missing revision or expected CC BY-SA license; review source')
    soup = BeautifulSoup(html, 'html.parser')
    if soup.select_one('.mw-disambig, .disambig, [typeof="mw:PageProp/disambiguation"]'):
        if session is None:
            raise ValueError('Possible disambiguation page; review source')
        verify_article(session, canonical, revision)
    # Use the same extraction rules as the existing cleaned Wikipedia collector.
    text = html_to_text(html)
    if len(text) < 400:
        raise ValueError('Extracted text shorter than 400 characters')
    key = 'IT_WIKI_SE_' + hashlib.sha1(title.casefold().encode('utf-8')).hexdigest()[:12].upper()
    slug = quote(canonical.replace(' ', '_'), safe='')
    return {'doc_id':key,'domain':'it','title':canonical,'text':text,
            'source_url':'https://vi.wikipedia.org/wiki/'+slug,
            'history_url':'https://vi.wikipedia.org/w/index.php?title='+slug+'&action=history',
            'publisher':'Wikipedia tiếng Việt (các tác giả đóng góp)',
            'license':license.get('title') or 'CC BY-SA (see license URL)',
            'license_url':license_url,'source_revision':revision,
            'downloaded_at':datetime.now(timezone.utc).isoformat(),
            'snapshot_sha256':hashlib.sha256(html.encode('utf-8')).hexdigest(),
            'approved_for_research':True,
            'rights_note':'Extracted and cleaned Wikipedia text; attribute authors via history, identify changes, comply with source license and exceptions. Images and standalone code may be omitted by extraction.'}, html

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--user-agent',required=True)
    p.add_argument('--approved',action='store_true',help='Confirm reuse terms and source reviewed')
    a=p.parse_args()
    if not a.approved: p.error('Read reuse terms and confirm --approved')
    if len(a.user_agent)<15 or ('@' not in a.user_agent and 'https://' not in a.user_agent):
        p.error('Provide a descriptive User-Agent with contact information')
    OUT.mkdir(parents=True, exist_ok=True); SNAP.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.headers.update({'User-Agent':a.user_agent,'Accept':'application/json'})
        for title in TITLES:
            key='IT_WIKI_SE_'+hashlib.sha1(title.casefold().encode('utf-8')).hexdigest()[:12].upper()
            dest=OUT/(key+'.json')
            if dest.exists():
                print('SKIP existing:',key); continue
            try:
                payload=get_page(session,title)
                if not payload: raise ValueError('Empty response')
                doc, html=prepare(payload,title,session)
                snapshot=SNAP/(key+'_'+str(doc['source_revision'])+'.html')
                if snapshot.exists():
                    if snapshot.read_bytes()!=html.encode('utf-8'):
                        raise ValueError('Existing HTML snapshot differs; review manually')
                else:
                    with snapshot.open('xb') as f: f.write(html.encode('utf-8'))
                with dest.open('x',encoding='utf-8') as f: json.dump(doc,f,ensure_ascii=False,indent=2)
                print('OK:',doc['title'],'->',dest.name,'|',len(doc['text'].split()),'words')
            except RuntimeError as exc:
                print('STOP:',exc);break
            except (requests.RequestException, ValueError, OSError) as exc:
                print('REVIEW:',title,exc)
            finally:
                time.sleep(1.5)
    print('SE total:',len(list(OUT.glob('IT_WIKI_SE_*.json'))),'/ 6')
    print('IT total:',len(list(OUT.glob('*.json'))))

if __name__=='__main__': main()
