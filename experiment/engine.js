"use strict";
// Use identical arithmetic in the browser and in the command-line replay.
const sig=x=>1/(1+Math.exp(-x)), inf=Infinity, eps=1e-12;
const buf=new ArrayBuffer(8),fl=new Float64Array(buf),bi=new BigUint64Array(buf);
function next(x){ if(x===0)return Number.MIN_VALUE;fl[0]=x;bi[0]+=x>0?1n:-1n;return fl[0] }
function score(model,x){
 let s=model[0];for(const tree of model[1]){
  let a=tree[0];while(a[0]!==-1){let v=x[a[0]];a=tree[(v==null?a[4]:v<=a[1])?a[2]:a[3]]}
  s+=a[1]
 }return sig(s)
}
function prune(t,i,x){
 let a=t[i];while(a[0]!==-1&&a[0]<10){let v=x[a[0]];a=t[(v==null?a[4]:v<=a[1])?a[2]:a[3]]}
 if(a[0]===-1)return a[1];
 const l=prune(t,a[2],x),r=prune(t,a[3],x);if(l===r)return l;
 return [a[0]-10,a[1],l,r]
}
function reduce(model,x){
 let s=model[0],trees=[];for(const t of model[1]){let z=prune(t,0,x);if(typeof z==='number')s+=z;else trees.push(z)}
 return [s,trees]
}
function high(t,lo,hi){
 while(typeof t!=='number'){
   let j=t[0];if(hi[j]<=t[1])t=t[2];else if(lo[j]>t[1])t=t[3];else return Math.max(high(t[2],lo,hi),high(t[3],lo,hi))
 }return t
}
function bound(m,lo,hi){let s=m[0];for(let t of m[1])s+=high(t,lo,hi);return sig(s)}
const startLo=[0,0,0,0,-inf,-inf,1],startHi=[inf,inf,inf,inf,inf,inf,4];
function quantile(m,parts,cut){
 let lo=startLo.slice(),hi=startHi.slice();
 for(let j=0;j<7;j++){
  let ok=false,prior=-inf;
  for(const end of [...parts[j],inf]){
    lo[j]=Math.max(startLo[j],next(prior));hi[j]=Math.min(startHi[j],end);prior=end;
    if(lo[j]<=hi[j]&&bound(m,lo,hi)>=cut-eps){ok=true;break}
  }
  if(!ok)return false;lo[j]=startLo[j];hi[j]=startHi[j]
 }return true
}
function point(l,h){
 if(h===inf)return l===-inf?0:l+Math.max(1,Math.abs(l)*0.1);
 if(l===-inf)return h-Math.max(1,Math.abs(h)*0.1);
 return (l+h)/2
}
// One axis. Return a constructive completion or prove that this box has no admissible summary.
function axis(lo,hi,j,n){
 const a=lo[j],b=hi[j],c=lo[j+2],e=hi[j+2],u=lo[j+4],w=hi[j+4];
 let r=0,d=0;
 if(n===1){if(c>0||u>0||w<0)return null}
 if(n===2){
  let dl=Math.max(u,c),dh=Math.min(w,e,b);
  if(dl>dh){dl=Math.max(u,-e);dh=Math.min(w,-c,b);if(dl>dh)return null}
  d=point(dl,dh);r=Math.abs(d)
 }
 if(n>=3){
   let dl=Math.max(u,-e),dh=Math.min(w,e,b);if(dl>dh)return null;
   d=point(dl,dh);r=point(Math.max(c,Math.abs(d)),e)
 }
 let l=point(Math.max(a,d),b),f=l-d;
 if(n===1)return [l];
 if(n===2)return [f,l];
 const middle=Math.min(l,f)+r;
 return n===3?[f,middle,l]:[f,middle,middle,l]
}
function summarise(u,v){
 return [u.at(-1),v.at(-1),Math.max(...u)-Math.min(...u),Math.max(...v)-Math.min(...v),u.at(-1)-u[0],v.at(-1)-v[0],u.length]
}
function dfs(m,x,model,cut,constrain,limit=Infinity){
 let lo=startLo.slice(),hi=startHi.slice(),nodes=0,depth=0,example=null,uncertain=false;
 function visit(n,dep){
   if(++nodes>limit){uncertain=true;return true}depth=Math.max(depth,dep);
   let u,v;
   if(constrain){u=axis(lo,hi,0,n);if(!u)return false;v=axis(lo,hi,1,n);if(!v)return false}
   let s=m[0],branch=null,spread=-1,leftFirst=true;
   for(let t of m[1]){
    while(typeof t!=='number'&&(hi[t[0]]<=t[1]||lo[t[0]]>t[1]))t=hi[t[0]]<=t[1]?t[2]:t[3];
    if(typeof t==='number'){s+=t;continue}
    let l=high(t[2],lo,hi),r=high(t[3],lo,hi);s+=Math.max(l,r);
    let diff=Math.abs(l-r);if(diff>spread){spread=diff;branch=t;leftFirst=l>=r}
   }
   if(sig(s)<cut-eps)return false;
   if(!branch){
    if(constrain){
     const z=summarise(u,v),p=score(model,x.slice(0,10).concat(z));
     if(Math.min(...u,...v)>0&&p>=cut+eps)example=[u,v,p];else uncertain=true;
    }return true
   }
   let j=branch[0],b=branch[1],oldL=lo[j],oldH=hi[j];
   for(let k=0;k<2;k++){
    if(leftFirst===(k===0))hi[j]=b;else lo[j]=next(b);
    let result=visit(n,dep+1);hi[j]=oldH;lo[j]=oldL;
    if(result)return true
   }return false
 }
 let read=false;
 if(constrain){
  for(let n=1;n<=4;n++){
    lo[6]=hi[6]=n;
    if(n===1)for(let j=2;j<6;j++)lo[j]=hi[j]=0;
    else if(n===2)for(let j=2;j<6;j++){lo[j]=startLo[j];hi[j]=startHi[j]}
    if(visit(n,0)){read=true;break}
  }
 }else read=visit(0,0);
 return {read,nodes,depth,example,uncertain}
}
function analyse(data,level,k,scope=-1,methods=true,progress=null,limit=Infinity){
 let ledger=[],examples=[],li=data.levels.indexOf(level);
 for(let i=0;i<data.rows.length;i++){
  let x=data.rows[i];if(scope!==-1&&x[17]!==scope)continue;
  let model=data.models[x[22]], [a,b]=model.cuts[li],p=score(model.v,x),v=p>=a;
  let ind=false,quart=false,req=false,box=false,nodes=0,depth=0,unknown=false;
  if(!v){
   let m=reduce(model.f,x);ind=bound(m,startLo,startHi)>=b-eps;
   if(ind){
    quart=quantile(m,model.intervals[k],b);
    if(methods)box=dfs(m,x,model.f,b,false,limit).read;
    let z=dfs(m,x,model.f,b,true,limit);
    req=z.read;nodes=z.nodes;depth=z.depth;unknown=z.uncertain;
    if(z.example)examples.push([i,...z.example]);
    if(!unknown&&req&&(!quart||(methods&&!box)))throw Error('Non-nested request '+i);
   }
  }
  const action=v||(req&&x[16]>0&&score(model.f,x)>=b);
  // A separate full-access pass supplies the reference only after the selective action is fixed.
  let q=x[16]>0?score(model.f,x):p,f=x[16]>0?q>=b:v;
  if(action!==(v||f))throw Error('Decision mismatch at '+i);
  ledger.push([i,p,q,+v,+f,+ind,+quart,+box,+req,nodes,depth,+unknown]);
  if(progress&&i%2000===0)progress(i,data.rows.length)
 }
 return {ledger,examples}
}
if(typeof module!=='undefined')module.exports={score,reduce,bound,startLo,startHi,quantile,dfs,analyse};
