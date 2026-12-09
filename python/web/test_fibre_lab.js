'use strict';

const assert = require('node:assert/strict');
require('./sim.js');
require('./families.js');
require('./studio-format.js');
require('./fibre-lab.js');
const K = global.Kaleidocycle, F = global.KaleidocycleFamilies, lab = global.KaleidocycleFibreLab;
const angle = (n) => F.criticalCircle(n, 3).torsionAngle;
const distance = (a, b) => Math.hypot(...a.map((x, i) => x - b[i]));
const alternating = (k) => K.curvatureAngles(k).reduce((s, x, i) => s + (i % 2 ? -x : x), 0);

const minimum = lab.makeSeed(7, angle(7));
assert.equal(lab.measure(minimum).rank, 16);
assert.equal(lab.measure(minimum).linearisedDimension, 2);
assert.deepEqual(lab.liveConstraints(minimum, minimum.curvatures), { rank: 16, linearisedDimension: 2 });
assert.ok(Math.abs(alternating(minimum.curvatures)) < 1e-11);
assert.ok(Math.abs(lab.measure(minimum).linking - 1.5) < 1e-10);
assert.ok(lab.measurePeriod(minimum).error < 1e-8);

for (const mu of [angle(7) + 0.00005, angle(7) + 0.01, 2, Math.PI - 0.10]) {
  const periods = [];
  for (const side of [1, -1]) {
    const model = lab.makeSeed(7, mu, side);
    assert.equal(Math.sign(alternating(model.curvatures)), side);
    assert.ok(Math.abs(model.torsionAngle - mu) < 1e-12);
    const state = lab.measure(model);
    assert.deepEqual(lab.liveConstraints(model, model.curvatures), { rank: state.rank, linearisedDimension: state.linearisedDimension });
    assert.equal(state.rank, 17); assert.equal(state.linearisedDimension, 1);
    assert.equal(state.span, 1); assert.ok(state.criticality > 0.001);
    const result = lab.measurePeriod(model);
    assert.ok(result.period > 1); assert.ok(result.error < 2e-6);
    periods.push(result.period);
    const restored = new K.Model(model.toJSON());
    assert.ok(Math.abs(restored.torsionAngle - mu) < 1e-10);
    assert.ok(distance(restored.curvatures, model.curvatures) < 1e-8);
  }
  assert.ok(Math.abs(periods[0] - periods[1]) < 1e-7);
}

const torus = lab.makeSeed(8, angle(8) + 0.01);
const d = lab.measure(torus);
assert.equal(d.rank, 19); assert.equal(d.linearisedDimension, 2);
assert.equal(d.span, 2); assert.ok(d.sine > 0.1); assert.ok(d.closure < 1e-12);
assert.ok(Math.abs(d.linking - 1.5) < 1e-9);
const before = torus.curvatures.slice();
lab.returns.forEach((vector, i) => {
  assert.ok(lab.checkReturn(torus, vector) < 1e-7);
  assert.deepEqual(torus.curvatures, before);
  assert.ok(distance(lab.cellCoordinates(...vector), i ? [0, 1] : [1, 0]) < 1e-13);
});
assert.ok(lab.checkReturn(torus, [0.3, 0.2]) > 0.5);
const rightAngle = F.criticalCircle(8, 4);
const resonant = new K.Model({ n: 8, hinges: rightAngle.binormals(0.05) });
assert.equal(lab.measure(resonant).sine, null);
assert.deepEqual(lab.liveConstraints(resonant, resonant.curvatures), { rank: 18, linearisedDimension: 3 });
const openPose = resonant.curvatures.slice();
openPose[0] += 0.25;
assert.equal(lab.liveConstraints(resonant, openPose), null);
const largeCircle = F.criticalCircle(121, 3);
const large = new K.Model({ n: 121, hinges: largeCircle.binormals(0.05) });
assert.equal(lab.measure(large).rank, null);
assert.deepEqual(lab.liveConstraints(large, large.curvatures), { rank: 244, linearisedDimension: 116 });
console.log('Fibre lab checks passed.');
