"""Three separate questions: event construction, simulator-to-road transport, and leave-driver-out acquisition."""
import sys,json,gzip,subprocess
from pathlib import Path
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r.parent))
from fit import model,GroupKFold,threadpool_limits,export,levels,B
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.model_selection import LeaveOneGroupOut
from metrics import metrics
widths=dict(zip(['D'+str(i) for i in range(1,7)],[1898,1786,1789,1595,1753,1475]))
features=['absx','margin','dx','slope','ddx','speed']
cases=['main','phase','width','hold','confirmbase','confirm','allwidth']
def make(case):
    d=pd.read_csv(r/'seconds.csv.gz',dtype={'trip':str})
    out=[];counts=np.zeros(4,int)
    for trip,g in d[d.offset==(.5 if case=='phase' else 0)].groupby('trip'):
        cond=g.condition.iloc[0];dr=g.driver.iloc[0];w=1850 if case=='width' else widths[dr]
        x=np.round(g.x.to_numpy()*1000);W=np.round(g.W.to_numpy()*1000);s=g.speed.to_numpy()
        good=(g.state.to_numpy()==2)&np.isfinite(x+W+s)&(s>0)
        b=W-w-2*abs(x);h=g.gap.to_numpy();times=g.t.to_numpy()
        rows=np.arange(len(g));k=8 if case.startswith('confirm') else 7
        for v in np.lib.stride_tricks.sliding_window_view(rows,k):
            counts[0]+=1
            if not good[v].all():continue
            counts[1]+=1
            if case!='allwidth' and (W[v]<=w).any():continue
            counts[2]+=1
            if (b[v[:4]]<0).any():continue
            counts[3]+=1
            i=v[3];c=b[v].copy()
            if case=='hold':c[4:]=W[i]-w-2*abs(x[v[4:]])
            a=np.flatnonzero(c[4:7]<0)
            lead=a[0]+1 if len(a) else 0
            if case=='confirm' and lead and (c[4+lead]>=0 or x[i+lead]*x[i+lead+1]<0):lead=0
            past=abs(x[v[:4]])/1000;u=h[v[:4]];u=u[np.isfinite(u)&(u>0)]
            z=[u[-1],np.ptp(u),u[-1]-u[0],len(u)] if len(u) else [np.nan,np.nan,np.nan,0]
            dx=x[i]-x[i-1];tlc=((W[i]-w)/2-np.sign(dx)*x[i])/abs(dx) if dx else 1e8
            out.append([dr,trip,cond,times[i],lead,w,*[past[-1],b[i]/2000,past[-1]-past[-2],(past[-1]-past[0])/3,past[-1]-2*past[-2]+past[-3],s[i]],*z,tlc,*(c[:7]/2000)])
    a=pd.DataFrame(out,columns=['driver','drive','condition','time','lead','width']+features+['last','range','delta','n','tlc']+['m'+str(j) for j in range(7)])
    print(case,counts,len(a),flush=True)
    return a,counts
def sim():
    a=pd.read_csv(B/'windows.csv.gz');p=a.x.to_numpy()-1.825
    prev=p-a.dx.to_numpy();prev2=a.ddx.to_numpy()-p+2*prev;prev3=p-3*a.dx3.to_numpy()
    X=np.column_stack([abs(p),a.margin,abs(p)-abs(prev),(abs(p)-abs(prev3))/3,abs(p)-2*abs(prev)+abs(prev2),a.speed])
    y=(a.lead>0).astype(int).to_numpy();pred=np.zeros(len(y))
    for tr,te in GroupKFold(5,shuffle=True,random_state=137).split(X,y,a.driver):
        pred[te]=model('tree').fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
    return model('tree').fit(X,y),np.percentile(pred[y==0],levels),np.percentile(a.tlc[y==0],100-np.array(levels))
def test(which="main",dest=r):
    frozen,fc,tc=sim();rows=[];flow=[]
    def report(d,c,k,label,act,score):
        y=(d.lead>0).astype(int)
        data=metrics(d,act)
        rows.append(dict(case=c,level=k,rule=label,**data,prev=y.mean(),auroc=roc_auc_score(y,score),ap=average_precision_score(y,score)))
    for c in (cases if which=='main' else [which]):
        d,flowcounts=make(c);X=d[features].to_numpy()
        pred=frozen.predict_proba(X)[:,1];y=(d.lead>0).astype(int).to_numpy()
        flow.append([c,*flowcounts,sum(y),d.driver.nunique(),d.drive.nunique()])
        for j,level in enumerate(levels):
            report(d,c,level,'frozen',pred>=fc[j],pred)
            report(d,c,level,'TLC',d.tlc<=tc[j],-d.tlc)
        if c!=which:continue
        d['frozen_score']=pred;d['frozen_warn']=(pred>=fc[3]).astype(int)
        d['TLC_warn']=(d.tlc<=tc[3]).astype(int)
        main=d.copy()
    d=main;X=d[features].to_numpy();Y=(d.lead>0).to_numpy().astype(int);groups=d.driver.to_numpy()
    h=d[['last','range','delta','n']].to_numpy();ok=h[:,3]>0
    # Keep positions of the original search implementation. The four constant columns and unused axis have no splits.
    x=np.c_[X,np.zeros((len(X),4))]
    Z=np.c_[x,h[:,0],h[:,0],h[:,1],h[:,1],h[:,2],h[:,2],h[:,3]]
    # Drop axis 2 for learning and map split columns to the engine. No invented physical channel.
    idx=[*range(6),10,12,14,16]
    z=Z[:,idx]
    meta=[];check=[];tall=[];pred=np.zeros((len(d),2));folds=np.zeros(len(d),int);estimators=[]
    for fold,(tr,te) in enumerate(LeaveOneGroupOut().split(X,Y,groups)):
        assert len(set(groups[tr]))==5
        a=np.zeros(len(tr));b=np.zeros(len(tr))
        for j,k in GroupKFold(3,shuffle=True,random_state=71).split(X[tr],Y[tr],groups[tr]):
            a[k]=model('tree').fit(X[tr[j]],Y[tr[j]]).predict_proba(X[tr[k]])[:,1]
            b[k]=a[k];u=tr[j][ok[tr[j]]];v=k[ok[tr[k]]]
            b[v]=model('tree').fit(z[u],Y[u]).predict_proba(z[tr[v]])[:,1]
        v=model('tree').fit(X[tr],Y[tr]);valid=tr[ok[tr]];m=model('tree').fit(z[valid],Y[valid])
        estimators.append(m)
        cuts=np.c_[np.percentile(a[Y[tr]==0],levels),np.percentile(b[Y[tr]==0],levels)]
        pred[te,0]=v.predict_proba(X[te])[:,1];pred[te,1]=pred[te,0]
        validte=te[ok[te]];pred[validte,1]=m.predict_proba(z[validte])[:,1]
        folds[te]=fold;em=export(m)
        for tree in em[1]:
            for node in tree:
                if node[0]!=-1:node[0]=idx[node[0]]
        meta.append(dict(v=export(v),f=em,cuts=cuts.tolist()))
        check.append(dict(driver=groups[te[0]],n=len(te),positive=Y[te].sum(),valid=ok[te].sum(),train=len(tr),train_valid=len(valid),train_valid_pos=Y[valid].sum(),tau_v=cuts[3,0],tau_f=cuts[3,1]))
    pd.DataFrame(check).to_csv(dest/'subjects.csv',index=False)
    D=np.c_[Z,np.zeros((len(d),5)),folds].astype(object);D[pd.isna(D)]=None
    blob=dict(rows=D.tolist(),models=meta,levels=levels)
    (dest/'trees.json.gz').write_bytes(gzip.compress(json.dumps(blob,allow_nan=False).encode(),mtime=0))
    subprocess.run(['node',str(r/'search.cjs'),str(dest)],check=True)
    re=pd.read_csv(dest/'access.csv');ex=json.loads(gzip.decompress((dest/'witness.json.gz').read_bytes()))
    for j,k in enumerate(levels):
        b=re[re.level==k].reset_index(drop=True)
        assert np.array_equal(b.i,np.arange(len(d)))
        cuts=np.array([m['cuts'][j] for m in meta])[folds]
        v=pred[:,0]>=cuts[:,0];f=np.where(ok,pred[:,1]>=cuts[:,1],v)
        assert np.array_equal(v,b.v) and np.array_equal(f,b.f) and not b.uncertain.any()
        assert np.array_equal(v|f,v|((b.ask==1)&f))
        assert ((b.ask<=b.light)&(b.light<=b.joint)&(b.joint<=b.ind)).all()
        exk=[a for a in ex if a[0]==k]
        assert [a[1] for a in exk]==b.i[b.ask==1].tolist()
        for fold,m in enumerate(estimators):
            examples=[a for a in exk if folds[a[1]]==fold]
            if not examples:continue
            rr=[];ids=[]
            for _,i,u,score in examples:
                assert min(u)>0 and 1<=len(u)<=4
                rr.append([*X[i],u[-1],np.ptp(u),u[-1]-u[0],len(u)]);ids.append(i)
            p=m.predict_proba(rr)[:,1];assert np.all(p>=cuts[ids,1]) and np.allclose(p,[a[-1] for a in examples],atol=1e-12,rtol=0)
        for tag,act in [('vehicle',v),('full',v|f)]:report(d,which,k,tag,act,pred[:,0] if tag=='vehicle' else np.maximum(pred[:,0]-cuts[:,0],np.where(ok,pred[:,1]-cuts[:,1],-1)))
        tall.append(dict(level=k,**b[['ind','joint','light','ask']].sum().to_dict(),verified=len(exk),usable=sum(ok&(b.ask==1)),add=sum(f&~v),changes=sum((v|f)!=(v|((b.ask==1)&f)))))
        if k==99.9:
            d['p']=pred[:,0];d['q']=pred[:,1];d['cutv']=cuts[:,0];d['cutf']=cuts[:,1]
            d=pd.concat([d,b.drop(columns=['level'])],axis=1)
    pd.DataFrame(flow,columns=['case','total','running','width_ok','eligible','positive','drivers','drives']).to_csv(dest/'flow.csv',index=False)
    d.to_csv(dest/'decisions.csv.gz',index=False)
    pd.DataFrame(rows).to_csv(dest/'evaluation.csv',index=False)
    pd.DataFrame(tall).to_csv(dest/'queries.csv',index=False)
    pd.DataFrame({'level':levels,'frozen_cut':fc,'tlc_cut':tc}).to_csv(dest/'frozen.csv',index=False)
    print(pd.DataFrame(rows).query("level==99.9").to_string(index=False));print(pd.DataFrame(tall).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):test()
