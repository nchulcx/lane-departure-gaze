// One shared tree traversal. For a cell only its largest admissible count matters.
const A=require('./engine.js'), fs=require('fs'),Z=require('zlib'),path=require('path');
const f=new Float64Array(1),ints=new BigUint64Array(f.buffer);
function up(x){if(x===0)return Number.MIN_VALUE; f[0]=x;ints[0]+=x>0?1n:-1n;return f[0]}
function high(t,l,h){while(typeof t!=='number'){
 if(h[t[0]]<=t[1])t=t[2];else if(l[t[0]]>t[1])t=t[3];else return Math.max(high(t[2],l,h),high(t[3],l,h))
}return t}
function feasible(l,h,j,n){
 const r=l[j+2],s=h[j+2],u=l[j+4],v=Math.min(h[j+4],h[j]);
 if(n===1)return r===0&&u<=0&&v>=0;
 if(u>v||u>s||v< -s)return false;
 return n>=3||v>=r||u<= -r;
}
function point(l,h){return !isFinite(h)?(!isFinite(l)?0:l+Math.max(1,Math.abs(l)/10)):!isFinite(l)?h-Math.max(1,Math.abs(h)/10):(l+h)/2}
function produce(l,h,j,n){
 if(n===1)return [point(l[j],h[j])];
 let r=l[j+2],s=h[j+2],u=l[j+4],v=Math.min(h[j+4],h[j]);
 let d=n>=3?point(Math.max(u,-s),Math.min(v,s)):v>=r?point(Math.max(u,r),Math.min(v,s)):point(Math.max(u,-s),Math.min(v,-r));
 let last=point(Math.max(l[j],d),h[j]),first=last-d;
 if(n===2)return [first,last];
 let m=Math.min(first,last)+point(Math.max(r,Math.abs(d)),s);
 return [first,...Array(n-2).fill(m),last]
}
function run(m,x,model,cut,mode){
 let l=A.startLo.slice(),h=A.startHi.slice(),nodes=0,example=null;
 function visit(){
  nodes++;let n=Math.floor(h[6]);
  if(mode===2&&(n<l[6]||!feasible(l,h,0,n)||!feasible(l,h,1,n)))return false;
  if(mode===1&&(l[4]>h[2]||h[4]<-h[2]||l[5]>h[3]||h[5]<-h[3]))return false;
  let score=m[0],split=null,d=-1,first;
  for(let t of m[1]){
   while(typeof t!=='number'&&(h[t[0]]<=t[1]||l[t[0]]>t[1]))t=h[t[0]]<=t[1]?t[2]:t[3];
   if(typeof t==='number'){score+=t;continue}
   const L=high(t[2],l,h),R=high(t[3],l,h);
   score+=Math.max(L,R);if(Math.abs(L-R)>d){d=Math.abs(L-R);split=t;first=L>=R}
  }
  if(1/(1+Math.exp(-score))<cut-1e-12)return false;
  if(!split){
    if(mode===2){
     const u=produce(l,h,0,n),v=produce(l,h,1,n);
     const z=[u.at(-1),v.at(-1),Math.max(...u)-Math.min(...u),Math.max(...v)-Math.min(...v),u.at(-1)-u[0],v.at(-1)-v[0],n];
     const p=A.score(model,x.slice(0,10).concat(z));
     if(Math.min(...u,...v)>0&&p>=cut+1e-12)example=[u,v,p];
    }
    return true
  }
  let j=split[0],b=split[1],oldL=l[j],oldH=h[j];
  for(let k=0;k<2;k++){
   if(first===(k===0))h[j]=b;else l[j]=up(b);
   const found=visit();h[j]=oldH;l[j]=oldL;if(found)return true
  }
  return false
 }
 let read=visit();return {read,nodes,example,uncertain:mode===2&&read&&!example}
}
module.exports={run,feasible,produce};
