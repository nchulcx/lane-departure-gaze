const trees = require('./engine.js');
const { run } = require('./nested.cjs');

// The callback provides the observed gaze features only after a request.
function decide(vehicleModel, combinedModel, thresholds, vehicle, getSummary) {
  const [vehicleCut, combinedCut] = thresholds;
  const vehicleScore = trees.score(vehicleModel, vehicle);
  if (vehicleScore >= vehicleCut) {
    return { vehicleScore, request: false, warn: true };
  }
  const reduced = trees.reduce(combinedModel, vehicle);
  const search = run(reduced, vehicle, combinedModel, combinedCut, 2);
  if (!search.read) return { vehicleScore, request: false, warn: false };
  const summary = getSummary();
  const observed = summary && summary[6] > 0 ? trees.score(combinedModel, vehicle.concat(summary)) : null;
  return { vehicleScore, request: true, warn: observed !== null && observed >= combinedCut, observed };
}
module.exports = { decide };
