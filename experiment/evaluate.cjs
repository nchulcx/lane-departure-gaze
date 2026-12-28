const fs=require('fs'),Z=require('zlib'),A=require('./engine.js');process.chdir(__dirname);
const d=JSON.parse(Z.gunzipSync(fs.readFileSync('data/models.json.gz')));
const levels=process.argv.slice(2).map(Number);
for(let level of levels.length?levels:[99.9,99.97,99.5,99,95]){
 const t=performance.now(),{ledger,examples}=A.analyse(d,level,4);
 for(let g of [0,1]){
 const sub=ledger.filter(r=>d.rows[r[0]][17]===g);
 console.log(level,g,'ind,q,box,proposed,nodes,max depth,uncertain', [5,6,7,8,9,10,11].map(j=>j===10?Math.max(...sub.map(r=>r[j])):sub.reduce((s,r)=>s+r[j],0)));
 }
 console.log('ms',performance.now()-t);
 let csv='i,p,q,v,f,ind,quart,box,ask,nodes,depth,uncertain\n'+ledger.map(r=>r.join(',')).join('\n');
 fs.writeFileSync('data/replay_'+level+'.csv.gz',Z.gzipSync(csv));fs.writeFileSync('data/witness_'+level+'.json.gz',Z.gzipSync(JSON.stringify(examples)));
}
