from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
V=['x','margin','dx','dx3','ddx','speed','steer','turn','throttle','brake']
G=['gx','gy','gx_range','gy_range','gx_delta','gy_delta','n_gaze']
def main(lo=250,hi=4000,prefix=''):
    rows=[]; tracks=[]; drives=0; eligible_drives=0
    manifest=json.loads((root/'source_manifest.json').read_text())
    for rel,url,sha,size in manifest:
        p=root/'source'/rel
        if hashlib.sha256(p.read_bytes()).hexdigest()!=sha: raise ValueError(p)
        driver=p.stem
        for drive,d in pd.read_csv(p).groupby('Drive'):
            if drive not in [4,5,6,7]: continue
            drives+=1
            d=d.sort_values('Time')
            A=lambda key:d[key].to_numpy(dtype=float)
            t=A('Time'); x=A('Lane.Position'); dist=A('Distance'); speed=A('Speed')
            gx=A('Gaze.X.Pos');gy=A('Gaze.Y.Pos')
            good=np.isfinite(gx+gy)&(gx>0)&(gy>0)
            st=A('Steering'); th=A('Acceleration'); br=A('Brake')
            within=(x>=.925)&(x<=2.725)
            inds=np.where((dist>=lo-50)&(dist<=hi+100))[0]
            tracks.extend(zip([driver]*len(inds),[drive]*len(inds),t[inds],x[inds],dist[inds]))
            prior=len(rows)
            for i in range(3,len(t)-3):
                w=np.arange(i-3,i+4);h=w[:4]
                if not (np.all(np.diff(t[w])==1) and np.all((dist[w]>=lo)&(dist[w]<=hi)&(speed[w]>0)&np.isfinite(x[w])) and np.all(within[h])): continue
                fut=np.flatnonzero(~within[w[4:]])
                lead=int(fut[0]+1) if fut.size else 0
                q=h[good[h]]
                g=[gx[q[-1]],gy[q[-1]],np.ptp(gx[q]),np.ptp(gy[q]),gx[q[-1]]-gx[q[0]],gy[q[-1]]-gy[q[0]],len(q)] if len(q) else [np.nan]*6+[0]
                dx=x[i]-x[i-1];margin=min(x[i]-.925,2.725-x[i])
                tlc=(2.725-x[i])/dx if dx>0 else (x[i]-.925)/(-dx) if dx<0 else 1e8
                rows.append([driver,drive,int(t[i]),dist[i],dist[w[-1]],lead,tlc,x[i],margin,dx,(x[i]-x[i-3])/3,dx-(x[i-1]-x[i-2]),speed[i],st[i],st[i]-st[i-1],th[i],br[i],*g])
            eligible_drives+=int(len(rows)>prior)
    df=pd.DataFrame(rows,columns=['driver','drive','time','dist','enddist','lead','tlc',*V,*G])
    df.to_csv(root/(prefix+'windows.csv.gz'),index=False)
    pd.DataFrame(tracks,columns=['driver','drive','time','x','dist']).to_csv(root/(prefix+'track.csv.gz'),index=False)
    print('files drives eligible_drives drivers windows gaze positives events',len(manifest),drives,eligible_drives,df.driver.nunique(),len(df),sum(df.n_gaze>0),sum(df.lead>0),df[df.lead>0].assign(event=lambda a:a.time+a.lead).drop_duplicates(['driver','drive','event']).shape[0])
if __name__=='__main__':main()
