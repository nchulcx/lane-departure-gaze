// Independent path comparison for the interval between the relaxed and certified request sets.
const fs=require('fs'), z=require('zlib'), A=require('./engine.js');



function up(x){const f=new Float64Array([x]);if(x===0)return Number.MIN_VALUE;
 new BigUint64Array(f.buffer)[0]+=x>0?1n:-1n;return f[0]}
function maxleaf(t,l,h) {
 if(typeof t==='number')return t;
 const [j,b,x,y]=t;
 if(h[j]<=b)return maxleaf(x,l,h);
 if(l[j]>b)return maxleaf(y,l,h);
 return Math.max(maxleaf(x,l,h),maxleaf(y,l,h))
}
function possible(l,h,mask){
 let low=Math.max(1,Math.ceil(l[6])),high=Math.min(4,Math.floor(h[6]));
 count:for(let n=low;n<=high;n++){
  for(let a=0;a<2;a++){
   let r=l[a+2],s=h[a+2],u=l[a+4],v=h[a+4];
   if(mask&4)v=Math.min(v,h[a]); // first >=0 (weak on the boundary)
   if(mask&1){u=Math.max(u,-s);v=Math.min(v,s)}
   if(u>v)continue count;
   if(n===1&&(mask&2)&&(r>0||u>0||v<0))continue count;
   if(n===2&&(mask&8)&&(Math.max(u,r)>Math.min(v,s)&&Math.max(u,-s)>Math.min(v,-r)))continue count
  }
  return n
 }
 return 0
}
function search(m,tau,mask){
 let l=A.startLo.slice(),h=A.startHi.slice(),target=Math.log((tau-1e-12)/(1-tau+1e-12));
 function go(){
  if(!possible(l,h,mask))return false;
  let score=m[0],j=-1,b,d=-1,first;
  for(let t of m[1]){
   while(typeof t!=='number'&&(h[t[0]]<=t[1]||l[t[0]]>t[1]))t=h[t[0]]<=t[1]?t[2]:t[3];
   if(typeof t==='number'){score+=t;continue}
   const L=maxleaf(t[2],l,h),R=maxleaf(t[3],l,h);
   score+=Math.max(L,R);if(Math.abs(L-R)>d){d=Math.abs(L-R);j=t[0];b=t[1];first=L>=R}
  }
  if(score<target)return false;if(j===-1)return true;
  let a=l[j],c=h[j];
  for(let k of [first,!first]){
   if(k)h[j]=b;else l[j]=up(b);
   const hit=go();h[j]=c;l[j]=a;if(hit)return true
  }
  return false
 }
 return go()
}
module.exports={search};
