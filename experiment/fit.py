"""Fit the 5 driver-disjoint models and export their numerical trees for the offline demo."""
from pathlib import Path
import sys, json, hashlib, zlib, gzip, time
import pandas as pd, numpy as np
from threadpoolctl import threadpool_limits
H=Path(__file__).resolve().parent
B=H.parent/'simulator'
sys.path.insert(0,str(B))
from benchmark import GroupKFold,train_pair,model,gainfit,V,G
O=H/'data';O.mkdir(exist_ok=True)
levels=[95,99,99.5,99.9,99.97]
def raw():
    return pd.concat([pd.read_csv(B/(p+'windows.csv.gz')).assign(seg=i) for i,p in enumerate(['','transfer_'])],ignore_index=True)
def export(m):
    trees=[]
    for stage in m._predictors:
        tree=[]
        for v in stage[0].nodes:
            if v['is_leaf']:tree.append([-1,float(v['value'])])
            else:tree.append([int(v['feature_idx']),float(v['num_threshold']),int(v['left']),int(v['right']),int(v['missing_go_to_left'])])
        trees.append(tree)
    return [float(m._baseline_prediction.item()),trees]
def build():
    d=raw()
    n=sum(d.seg==0)
    group=d.driver.to_numpy();x=d[V].to_numpy();z=d[V+G].to_numpy();av=d.n_gaze.to_numpy()>0;y=(d.lead>0).to_numpy(int)
    pred=pd.concat([pd.read_csv(B/(p+'pred_tree_3.csv.gz')) for p in ['','transfer_']],ignore_index=True)
    pred['seg']=d.seg
    keys=['seg','driver','drive','time']
    pred=d[keys].merge(pred,on=keys,how='left',validate='one_to_one')
    assert d[['driver','drive','time']].equals(pred[['driver','drive','time']])
    meta=[];tab=[];predictions=[];np.set_printoptions(precision=4)
    for fold,(tr,t) in enumerate(GroupKFold(5,shuffle=True,random_state=137).split(x[:n],y[:n],group[:n])):
        test=np.flatnonzero(np.isin(group,np.unique(group[t])));assert pred.fold.iloc[test].eq(fold).all()
        a=np.zeros(len(tr));b=a.copy()
        for j,k in GroupKFold(3,shuffle=True,random_state=71).split(x[tr],y[tr],group[tr]):
            a[k],b[k]=train_pair(x,z,y,av,tr[j],tr[k],'tree')
        pos=tr[av[tr]]
        mv=model('tree').fit(x[tr],y[tr]);mf=model('tree').fit(z[pos],y[pos])
        v=mv.predict_proba(x[test])[:,1];f=mf.predict_proba(z[test])[:,1]
        assert np.allclose(v,pred.vehicle.iloc[test]) and np.allclose(np.where(av[test],f,v),pred.fusion.iloc[test])
        cuts=[[np.percentile(a[y[tr]==0],p),np.percentile(b[y[tr]==0],p)] for p in levels]
        intervals={str(k):[np.unique(np.quantile(z[pos,10+j],np.arange(1,k)/k)).tolist() for j in range(7)] for k in [2,4,8,16]}
        bounds=[np.max(z[pos,10:12],axis=0).tolist(),np.min(z[pos,10:12],axis=0).tolist()]
        meta.append(dict(v=export(mv),f=export(mf),cuts=cuts,intervals=intervals,bounds=bounds))
        c,e=cuts[3];potential=(a<c)&(b>=e)&av[tr]
        adgain,_=gainfit(x,tr,test,potential*(y[tr]-(1-y[tr])*c/(1-c)))
        flip,_=gainfit(x,tr,test,potential.astype(float))
        tab.append(pd.DataFrame(dict(i=test,v=v,f=f,cutv=c,cutf=e,addition_gain=adgain,disagreement=flip,fold=fold)))
        print(fold,len(tr),len(test),cuts[3],flush=True)
    ledger=pd.concat(tab).sort_values('i').reset_index(drop=True)
    ledger.to_csv(O/'score.csv.gz',index=False)
    # Array order. 0:10 vehicle, 10:17 gaze, 17 segment, 18 driver, 19 drive, 20 time, 21 lead, 22 fold, 23 seeded random tie.
    records=d[V+G+['seg','driver','drive','time','lead']].copy()
    records['driver']=records.driver.str.slice(1).astype(int)
    records['fold']=pred.fold;records['tie']=pred.random
    arr=records.to_numpy(dtype=object);arr[pd.isnull(arr)]=None
    raw_bytes=json.dumps(dict(models=meta,levels=levels,rows=arr.tolist()),allow_nan=False,separators=(',',':')).encode()
    (O/'models.json.gz').write_bytes(gzip.compress(raw_bytes,compresslevel=6,mtime=0))
    print(len(raw_bytes),hashlib.sha256(raw_bytes).hexdigest())
if __name__=='__main__':
    with threadpool_limits(1):build()
