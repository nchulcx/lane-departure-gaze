const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const assert = require('node:assert/strict');
const trees = require('./engine.js');
const { run } = require('./nested.cjs');
const { decide } = require('./decision.cjs');

const filename = process.argv[2] || path.join(__dirname, 'data', 'models.json.gz');
const data = JSON.parse(zlib.gunzipSync(fs.readFileSync(filename)));
const index = data.levels.indexOf(99.9);
assert.ok(index >= 0);
const counts = { decisions: 0, joint: 0, range: 0, constrained: 0, disagreements: 0 };
for (const row of data.rows) {
  const model = data.models[row[22]];
  const cuts = model.cuts[index];
  const vehicle = row.slice(0, 10);
  const decision = decide(model.v, model.f, cuts, vehicle, () => row.slice(10, 17));
  counts.decisions++;
  counts.constrained += Number(decision.request);
  if (decision.vehicleScore < cuts[0]) {
    const reduced = trees.reduce(model.f, vehicle);
    if (trees.bound(reduced, trees.startLo, trees.startHi) >= cuts[1] - 1e-12) {
      counts.joint += Number(run(reduced, vehicle, model.f, cuts[1], 0).read);
      counts.range += Number(run(reduced, vehicle, model.f, cuts[1], 1).read);
    }
  }
  const full = decision.vehicleScore >= cuts[0] || (row[16] > 0 && trees.score(model.f, row) >= cuts[1]);
  counts.disagreements += Number(full !== decision.warn);
}
console.table(counts);
assert.deepEqual(counts, { decisions: 111075, joint: 2291, range: 2238, constrained: 2231, disagreements: 0 });
