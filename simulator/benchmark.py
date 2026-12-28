from pathlib import Path
import argparse,time,json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier as HBC,HistGradientBoostingRegressor as HBR
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from cohort import root,V,G
from time import perf_counter
def model(kind):
    if kind=='linear': return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(C=1,max_iter=400))
    return HBC(max_iter=80,max_leaf_nodes=9,min_samples_leaf=35,l2_regularization=2,early_stopping=False,random_state=38)
def train_pair(X,Z,y,g,train,test,kind):
    m0=model(kind).fit(X[train],y[train]); p=m0.predict_proba(X[test])[:,1]
    avail=train[g[train]]; m1=model(kind).fit(Z[avail],y[avail]);q=p.copy()
    if g[test].any(): q[g[test]]=m1.predict_proba(Z[test[g[test]]])[:,1]
    return p,q
def gainfit(X,tr,te,reward):
    reg=HBR(max_iter=45,max_leaf_nodes=5,min_samples_leaf=100,l2_regularization=4,early_stopping=False,random_state=42)
    reg.fit(X[tr],reward)
    return reg.predict(X[te]),reg.predict(X[tr])
def ranks(a):
    return pd.Series(a).rank(method='first',ascending=False).to_numpy()
def main(h,kind,transfer=False):
    d=pd.read_csv(root/'windows.csv.gz')
    n=len(d)
    if transfer:
        d=pd.concat([d,pd.read_csv(root/'transfer_windows.csv.gz')],ignore_index=True)
    g=d.n_gaze.to_numpy()>0; X=d[V].to_numpy(); Z=d[V+G].to_numpy()
    group=d.driver.to_numpy(); y=((d.lead>0)&(d.lead<=h)).to_numpy(int)
    rng=np.random.default_rng(137);rnd=rng.random(len(d));tic=perf_counter()
    parts=[]
    for fold,(tr,te) in enumerate(GroupKFold(5,shuffle=True,random_state=137).split(X[:n],y[:n],group[:n])):
        if transfer: te=np.flatnonzero((np.arange(len(d))>=n)&np.isin(group,np.unique(group[te])))
        o=np.zeros(len(tr));u=o.copy()
        for a,b in GroupKFold(3,shuffle=True,random_state=71).split(X[tr],y[tr],group[tr]):
            o[b],u[b]=train_pair(X,Z,y,g,tr[a],tr[b],kind)
        p,q=train_pair(X,Z,y,g,tr,te,kind)
        loss=lambda prob: -(y[tr]*np.log(np.clip(prob,1e-8,1))+(1-y[tr])*np.log(np.clip(1-prob,1e-8,1)))
        info,_=gainfit(X,tr,te,loss(o)-loss(u))
        base=d.iloc[te][['driver','drive','time','dist','enddist','lead','n_gaze','tlc']].copy()
        base['fold']=fold;base['y']=y[te];base['vehicle']=p;base['fusion']=q;base['random']=rnd[te];base['info']=info
        for level in [90,95,98,99.9,99.97]:
            t0,t1=[np.percentile(v[y[tr]==0],level) for v in (o,u)]
            a0=o>=t0;a1=np.where(g[tr],u>=t1,a0)
            price=t0/(1-t0)
            reward=(a1.astype(float)-a0)*(y[tr]-(1-y[tr])*price)
            score,in_fit=gainfit(X,tr,te,reward)
            base['a0_'+str(level)]=np.int8(p>=t0);base['a1_'+str(level)]=np.int8(np.where(g[te],q>=t1,p>=t0))
            base['gate_'+str(level)]=score;base['price_'+str(level)]=price
            base['cut_'+str(level)]=np.quantile(in_fit,.8)
            base['tlc_'+str(level)]=(d.tlc.to_numpy()[te]<=np.percentile(d.tlc.to_numpy()[tr][y[tr]==0],100-level)).astype(int)
        parts.append(base)
    out=pd.concat(parts).sort_values(['driver','drive','time'])
    prefix='transfer_' if transfer else ''
    out.to_csv(root/f'{prefix}pred_{kind}_{h}.csv.gz',index=False)
    print(kind,h,len(out),round(perf_counter()-tic,2),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):
        for h,kind in [(3,'tree'),(3,'linear'),(1,'tree'),(2,'tree')]:main(h,kind)
