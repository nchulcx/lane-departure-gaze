const assert = require('node:assert/strict');
const { decide } = require('../experiment/decision.cjs');
const fixture = require('./T039.json');

for (const event of fixture.cases) {
  let reads = 0;
  const result = decide(fixture.vehicleModel, fixture.combinedModel, fixture.thresholds, event.vehicle, () => {
    reads += 1;
    return event.summary;
  });
  assert.equal(reads, Number(event.time === 150));
  assert.equal(result.warn, true);
  assert.equal(result.vehicleScore.toFixed(3), event.time === 150 ? '0.268' : '0.452');
  if (result.request) assert.equal(result.observed.toFixed(3), '0.383');
  console.log(JSON.stringify({ time: event.time, ...result }));
}
