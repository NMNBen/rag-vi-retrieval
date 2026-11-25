"""Import reviewed Vietnamese VOER SQL modules from local UTF-8 text files.
Place this script in scripts/. No network calls. Default = preview only.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://www.voer.edu.vn/m/'
MODULES = [
    ('DBMS','Tổng quan về DBMS và SQL sever','tong-quan-ve-dbms-va-sql-sever/df67417f'),
    ('DDL','Ngôn ngữ định nghĩa dữ liệu','ngon-ngu-dinh-nghia-du-lieu/a61dadee'),
    ('DML','Ngôn ngữ thao tác dữ liệu','ngon-ngu-thao-tac-du-lieu/d6a4172b'),
    ('JOIN','Phép nối','phep-noi/67d8246a'),
    ('VIEW','Làm việc với View ( khung nhìn )','lam-viec-voi-view-khung-nhin/3d2ab5b9'),
    ('SECURITY','Bảo mật trong SQL','bao-mat-trong-sql/ac9d8195'),
    ('PROCEDURE','Thủ tục lưu trữ','thu-tuc-luu-tru/42411b5a'),
    ('TRANSACTION','Giao dịch SQL','giao-dich-sql/18941bab'),
]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true')
    p.add_argument('--approved',action='store_true',help='Confirm source, title and reuse license checked for every supplied file')
    args=p.parse_args()
    if args.apply and not args.approved:
        p.error('--apply requires --approved after reviewing source and license')
    src=ROOT/'source_snapshots'/'voer_sql'
    out=ROOT/'data'/'raw'/'it'
    src.mkdir(parents=True,exist_ok=True)
    ready=[]
    for key,title,slug in MODULES:
        doc_id='IT_VOER_SQL_'+key
        path=src/(key+'.txt')
        dest=out/(doc_id+'.json')
        if dest.exists():
            print('SKIP existing:',doc_id);continue
        if not path.exists():
            print('MISSING:',path.name,BASE+slug);continue
        data=path.read_bytes()
        try: text=data.decode('utf-8-sig').strip()
        except UnicodeError:
            print('SKIP invalid UTF-8:',path.name);continue
        if len(text)<400 or '\ufffd' in text:
            print('SKIP short or invalid text:',path.name);continue
        if text.startswith(('<!DOCTYPE','<html','<!doctype')):
            print('SKIP HTML instead of text:',path.name);continue
        record={'doc_id':doc_id,'domain':'it','title':title,'text':text,
                  'source_url':BASE+slug,'publisher':'Tổ HTTT Đại học Công nghiệp Hà Nội / VOER',
                  'license':'CC BY 3.0','license_url':'https://creativecommons.org/licenses/by/3.0/',
                  'downloaded_at':datetime.now(timezone.utc).isoformat(),
                  'source_revision':None,'snapshot_sha256':hashlib.sha256(data).hexdigest(),
                  'approved_for_research':args.approved,
                  'rights_note':'Manual text selection from VOER module; headings and SQL examples retained where available; author and license credited. Snapshot hash is local text, not website revision. Import timestamp is not verified publication or download date. Older SQL Server material; check version and exceptions.'}
        print('READY:',doc_id,len(text.split()),'words |',text[:100].replace('\n',' '))
        ready.append((dest,record))
    if args.apply:
        out.mkdir(parents=True,exist_ok=True)
        for dest,record in ready:
            with dest.open('x',encoding='utf-8') as f:
                json.dump(record,f,ensure_ascii=False,indent=2)
            print('OK:',dest.name)
    else:
        print('DRY RUN: no corpus files modified.')
    print('Ready:',len(ready),'| SQL existing:',len(list(out.glob('IT_VOER_SQL_*.json'))),'| IT total:',len(list(out.glob('*.json'))))

if __name__=='__main__':
    main()
