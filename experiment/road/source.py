"""Verify Git blobs and prepare one observation per completed second. No raw location data."""
import json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd
r=Path(__file__).resolve().parent
commit='bf85928181e3c062d4b4b8c1e5becb6f8319bcaf'
raw=r.parent/'_tmp'/'source'
raw.mkdir(parents=True,exist_ok=True)
def load(f):
    key=f['path'].split('/')[2][:14]
    suffix='L' if 'LANE' in f['path'] else 'F'
    p=raw/(key+suffix+'.txt')
    if not p.exists():
        import requests
        a=requests.get('https://raw.githubusercontent.com/navidakbari/ENEL645_Project/'+commit+'/'+f['path'],timeout=120)
        a.raise_for_status();p.write_bytes(a.content)
    b=p.read_bytes().replace(b'\r\n',b'\n')
    def digest(s):return hashlib.sha1(('blob '+str(len(s))+'\0').encode()+s).hexdigest()
    for end in (b'',b'\n',b' \n',b' ',b'\n\n'):
        orig=b.rstrip()+end
        if digest(orig)==f['sha'] and len(orig)==f['size']:break
    else:raise ValueError((p,len(b),f['size'],b[-35:]))
    from io import BytesIO
    y=np.loadtxt(BytesIO(orig))
    assert y.shape[1]==5
    print(key,suffix,len(y),'nonincreasing',sum(np.diff(y[:,0])<=0),np.unique(y[:,4],return_counts=True) if suffix=='L' else np.quantile(y[:,1],[0,.5,.99,1]))
    return y[np.argsort(y[:,0],kind='stable')]
def create():
    ls=[a for a in json.loads((r/'manifest.json').read_text()) if 'PROC_LANE' in a['path']]
    fs={a['path'].split('/')[2]:a for a in json.loads((r/'front.json').read_text())}
    assert len(ls)==len(fs)==18
    logs=[];hashes=[]
    for a in ls:
        name=a['path'].split('/')[2];key=name[:14]
        L=load(a);F=load(fs[name])
        for off in (0,.5):
            t=np.arange(int(min(L[0,0],F[0,0])),int(max(L[-1,0],F[-1,0]))+2)+off
            w=pd.DataFrame(dict(t=t,offset=off,driver=name.split('-')[2],trip=key,condition=name.split('-')[3]))
            for z,names in [(L,['lt','x','angle','W','state']),(F,['ft','gap','headway','traffic','speed'])]:
                k=np.searchsorted(z[:,0],t,side='right')-1;good=(k>=0)&(z[k,0]>t-1)
                w[names]=np.where(good[:,None],z[k],np.nan)
            logs.append(w)
    D=pd.concat(logs,ignore_index=True)
    D=D.drop(columns=['headway','traffic'])
    D.to_csv(r/'seconds.csv.gz',index=False)
    print(D.query('offset==0 and state==2')[['x','angle','W','speed','gap']].describe())
if __name__=='__main__':create()
