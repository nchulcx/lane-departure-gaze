const fs=require('fs'),Z=require('zlib'),A=require('../engine.js'),S=require('../structure.cjs');process.chdir(process.argv[2]||__dirname);
const D=JSON.parse(Z.gunzipSync(fs.readFileSync('trees.json.gz'))),out=['level,i,v,f,ind,joint,light,ask,uncertain'],ex=[];
for(let k=0;k<D.levels.length;k++){
 for(let i=0;i<D.rows.length;i++){
 let x=D.rows[i],m=D.models[x[22]],[a,b]=m.cuts[k],v=A.score(m.v,x)>=a,ind=false,joint=false,light=false,ask=false,uncertain=false;
 if(!v){
   const sub=A.reduce(m.f,x);ind=A.bound(sub,A.startLo,A.startHi)>=b-1e-12;
   if(ind){
    joint=A.dfs(sub,x,m.f,b,false).read;
    light=S.search(sub,b,1);
    let ans=A.dfs(sub,x,m.f,b,true);ask=ans.read;uncertain=ans.uncertain;
    if(ans.example)ex.push([D.levels[k],i,ans.example[0],ans.example[2]]);
   }
 }
 let f=x[16]>0?A.score(m.f,x)>=b:v;
 out.push([D.levels[k],i,+v,+f,+ind,+joint,+light,+ask,+uncertain].join(','))
 }
}
fs.writeFileSync('access.csv',out.join('\n'));fs.writeFileSync('witness.json.gz',Z.gzipSync(JSON.stringify(ex)));
