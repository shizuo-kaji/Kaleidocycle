'use strict';
const assert = require('node:assert/strict');
require('./sim.js');
require('./families.js');
require('./fibre-lab.js');
require('./configuration-chart.js');

const K = global.Kaleidocycle, F = global.KaleidocycleFamilies;
const { create, createSaddle } = global.KaleidocycleConfigurationChart;
const sample = name => new K.Model(require('../data/kaleidocycles/' + name + '.json'));
const norm = a => Math.hypot(...a);
const distance = (a,b) => norm(a.map((v,i) => v - b[i]));

function validateTarget(model, chart, x, y, sheet = 0) {
  const original = model.snapshot();
  const target = chart.target(x, y, sheet);
  assert.ok(target, 'No target at ' + [x,y,sheet]);
  assert.deepEqual(model.snapshot(), original);
  model.curvatures = target.curvatures;
  model.update();
  const closure = K.closureData(model.configuration, model.sign);
  assert.ok(closure.nearTarget && norm(closure.residual) < 3e-8);
  const actual = chart.coordinates(model);
  assert.ok(actual && distance(actual, [x,y]) < 1e-5, [actual,x,y].toString());
  if (chart.kind === 'saddle' && y !== 0) assert.equal(chart.sheetOf(model), sheet);
  return target.curvatures;
}

const mu7 = F.criticalCircle(7,3).torsionAngle;
const seven = global.KaleidocycleFibreLab.makeSeed(7, mu7 + 0.045);
const eight = sample('generic_k8_nonoriented');
const mirrorEight = new K.Model({n: 8, hinges: F.mirrorHinges(eight.hinges())});
for (const model of [seven, eight, mirrorEight]) {
  const chart = create(model), d = model.n - 6, seed = model.snapshot();
  assert.equal(chart.kind, 'local');
  assert.equal(chart.dimension, d);
  assert.deepEqual(chart.coordinates(model), [0,0]);
  assert.equal(chart.target(1.1,0), null);
  assert.equal(chart.target(NaN,0), null);
  for (const x of [-1,-0.6,0,0.47,1]) {
    for (const y of d === 2 ? [-1,-0.55,0,0.32,1] : [0]) validateTarget(model, chart, x,y);
  }
  model.restore(seed);
  model.advanceFlow('hierarchy', 1, 0.015);
  const xy = chart.coordinates(model);
  assert.ok(xy && norm(xy) > 1e-4);
  const expected = model.curvatures.slice();
  assert.ok(distance(validateTarget(model, chart, ...xy), expected) < 3e-8);
  model.torsionAngle += 0.05;
  assert.equal(chart.coordinates(model), null);
  model.restore(seed);
  for (let i = 0; i < 500 && chart.coordinates(model); i++) model.advanceFlow('hierarchy', 1, 0.02);
  assert.equal(chart.coordinates(model), null);
  assert.deepEqual(create(model).coordinates(model), [0,0]);
}

const circle = F.criticalCircle(8,4);
for (const phase of [0, 0.3, 1.9, 4.0]) {
  const saddle = new K.Model({n: 8, hinges: circle.hingesAt(phase)});
  const singular = create(saddle);
  assert.equal(singular.kind, 'unavailable');
  assert.equal(singular.dimension, null);
  assert.equal(singular.linearisedDimension, 3);
  const chart = createSaddle(saddle);
  assert.equal(chart.kind, 'saddle');
  assert.equal(chart.dimension, 2);
  for (const x of [-1,-0.43,0,0.54,1]) {
    assert.deepEqual(chart.target(x,0,0), chart.target(x,0,1));
    for (const y of [-1,-0.1,0.0005,0.5,1]) {
      const a = validateTarget(saddle, chart, x,y,0);
      const b = validateTarget(saddle, chart, x,y,1);
      assert.ok(distance(a,b) > Math.abs(y) * 0.02);
    }
  }
  assert.equal(chart.target(0,0.3,2), null);
}

const large = sample('generic_k9_oriented');
assert.equal(create(large).dimension, 3);
assert.equal(createSaddle(large), null);
large.curvatures[0] += 0.3;
assert.equal(create(large).dimension, null);
console.log('Fixed-torsion local charts and both K8 saddle sheets passed.');

require('./configuration-orbits.js');
const orbits = global.KaleidocycleConfigurationOrbits, lab = global.KaleidocycleFibreLab;
for (const key of ['mobius_k7_oriented', 'mobius_k8_nonoriented', 'mobius_k9_oriented']) {
  const model = sample(key), circle = orbits.principalCircle(model);
  assert.ok(circle);
  const chart = orbits.phaseCircle(circle);
  assert.ok(distance(chart.target(...chart.coordinates(model)).curvatures, model.curvatures) < 7e-6);
  for (const phase of [0, .25, .5, .75, .999]) {
    model.curvatures = chart.target(phase).curvatures;
    model.update();
    const delta = Math.abs(chart.coordinates(model)[0] - phase);
    assert.ok(Math.min(delta, 1 - delta) < 1e-8);
  }
}

for (const sign of [1, -1]) {
  const model = lab.makeSeed(7, mu7 + .045, sign), initial = model.snapshot();
  const { period, error } = lab.measurePeriod(model);
  lab.advance(model, 1, period * .2);
  const chart = orbits.periodic(model, {seed: initial, times: [period * .2, 0], period, error});
  assert.deepEqual(chart.components, ['Component +', 'Component −']);
  assert.ok(distance(chart.coordinates(model), [.2, Number(sign < 0)]) < 1e-9);
  const opposite = chart.target(.2, Number(sign > 0));
  assert.ok(norm(opposite.curvatures.map((v,i) => v + model.curvatures[i])) < 1e-7);
  model.curvatures = opposite.curvatures;
  model.update();
  assert.ok(norm(model.residual()) < 1e-7);
  lab.advance(model, 1, period * .012);
  assert.ok(distance(chart.coordinates(model), [.212, Number(sign > 0)]) < 1e-6);
}
const torusModel = sample('generic_k8_nonoriented');
const torusChart = orbits.periodic(torusModel);
assert.equal(torusChart.kind, 'torus');
torusModel.curvatures = torusChart.target(.28, .33).curvatures;
torusModel.update();
assert.ok(norm(torusModel.residual()) < 1e-7);
torusModel.advanceFlow('negative', 1, -0.007);
const tracked = torusChart.coordinates(torusModel);
assert.ok(distance(tracked, [.28,.33]) > 1e-5);
assert.ok(distance(torusChart.target(...tracked).curvatures, torusModel.curvatures) < 8e-8);
const reopened = orbits.periodic(sample('generic_k8_nonoriented'));
torusModel.curvatures = torusChart.target(.49, .57).curvatures;
torusModel.update();
assert.ok(distance(reopened.coordinates(torusModel), [.49,.57]) < 1e-6);
const preset = lab.makeSeed(8, F.criticalCircle(8,3).torsionAngle + .01);
const seed = preset.snapshot(), times = [.2, -.25];
lab.advance(preset, 1, times[0]); lab.advance(preset, 2, times[1]);
const presetChart = orbits.periodic(preset, {seed, times});
const expected = lab.cellCoordinates(...times).map(v => v - Math.floor(v));
assert.ok(distance(presetChart.coordinates(preset), expected) < 1e-10);
assert.ok(distance(presetChart.target(...expected).curvatures, preset.curvatures) < 1e-7);
// On a critical circle every flow moves the phase at a constant rate: X(1) is
// a constant multiple of the tangent, and X(j), X(-1) are the closed-form
// multiples of X(1). The studio moves a ring on a known circle by these rates.
require('./stationary.js');
const S = global.KaleidocycleStationary;
const inner = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
for (const [n, m, j, mirror] of [[9,3,1,false], [11,5,2,false], [11,5,2,true], [20,8,2,true], [24,12,3,false]]) {
  const circle = F.criticalCircle(n, m, j, {mirror});
  const tangent = orbits.circleTangent(circle, .137), h = 1e-5;
  const ahead = orbits.circleCurvatures(circle, .137 + h), behind = orbits.circleCurvatures(circle, .137 - h);
  assert.ok(distance(tangent, ahead.map((v, i) => (v - behind[i]) / (2 * h))) < 1e-6 * norm(tangent));
  const rates = [.05, .31, .62, .9].map(phase => {
    const kappa = orbits.circleCurvatures(circle, phase), t = orbits.circleTangent(circle, phase);
    const field = K.hierarchyField(kappa, 1, circle.sign), rate = inner(field, t) / inner(t, t);
    assert.ok(distance(field, t.map(v => rate * v)) < 1e-12 * norm(field));
    return rate;
  });
  assert.ok(Math.max(...rates) - Math.min(...rates) < 1e-12 * Math.abs(rates[0]));
  const kappa = orbits.circleCurvatures(circle, .137);
  const lambda = K.recurrenceDiagnostics(kappa, circle.torsionAngle, circle.sign).multiplier;
  const beta = S.flowProportionality(lambda, S.stationaryInvariant(kappa, lambda, circle.sign), 5);
  const fields = beta.map((b, i) => [b, K.hierarchyField(kappa, i + 1, circle.sign)]);
  if (circle.sign === -1) {
    fields.push([S.sineGordonProportionality(kappa, lambda, circle.torsionAngle),
      K.sineGordonField(kappa, circle.torsionAngle, -1)]);
  }
  for (const [constant, field] of fields) {
    const rate = inner(field, tangent) / inner(tangent, tangent);
    assert.ok(Math.abs(rate - constant * rates[0]) < 1e-10 * Math.max(1, Math.abs(constant)) * Math.abs(rates[0]));
  }
}
console.log('Exact phases, constant phase rates, both K7 components and K8 period cells passed.');
