"""Fetch only the R-friendly component from the authors' OSF project and verify hashed files."""
import concurrent.futures as cf
import hashlib,json,time
from pathlib import Path
from urllib.parse import urlparse
import requests
ROOT=Path(__file__).resolve().parent
DEST=ROOT/'source'
START='https://api.osf.io/v2/nodes/c42cn/files/osfstorage/5919b6789ad5a1024ea6e520/?page%5Bsize%5D=100'
def get(url):
    if urlparse(url).hostname not in {'osf.io','files.osf.io','api.osf.io'}:raise ValueError(url)
    for i in range(4):
        try:
            r=requests.get(url,timeout=(12,40));r.raise_for_status();return r
        except requests.RequestException:
            if i==3:raise
            time.sleep(1+i)
def listdir(task):
    folder,url=task
    out=[]
    while url:
        reply=get(url).json();out.extend(reply['data']);url=reply['links']['next']
    return folder,out
def download(item):
    name,url,sha,sz=item;p=DEST/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==sha:return
    b=get(url).content
    if len(b)!=sz or hashlib.sha256(b).hexdigest()!=sha:raise ValueError(name)
    p.write_bytes(b)
def main():
    todo=[('',START)];files=[]
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        while todo:
            new=[]
            for directory,items in pool.map(listdir,todo):
                for obj in items:
                    a=obj['attributes'];name=a['name']
                    if '/' in name or '\\' in name or name in ['.','..']:raise ValueError(name)
                    rel=str(Path(directory)/name)
                    if a['kind']=='folder':new.append((rel,obj['relationships']['files']['links']['related']['href']))
                    elif a['size']<100000000:files.append((rel,obj['links']['download'],a['extra']['hashes']['sha256'],a['size']))
            print('index',len(new),len(files),flush=True);todo=new
        (ROOT/'source_manifest.json').write_text(json.dumps(files,indent=1))
        for i,_ in enumerate(pool.map(download,files)):
            if i%20==0:print('received',i+1,len(files),flush=True)
if __name__=='__main__':main()
