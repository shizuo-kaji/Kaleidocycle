"use strict";

// Node checks of stationary.js and of the list of critical circles in
// families.js against src/kaleidocycle (stationary.py, elliptic.py).

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

require("./sim.js");
require("./families.js");
require("./stationary.js");
require("./axial-lab.js");

const K = global.Kaleidocycle;
const F = global.KaleidocycleFamilies;
const S = global.KaleidocycleStationary;
const A = global.KaleidocycleAxialLab;

const near = (actual, expected, tolerance, label = "") =>
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${label} ${actual} != ${expected} (tolerance ${tolerance})`,
  );
const modelOf = (circle, phase) => new K.Model({
  n: circle.n,
  hinges: circle.hingesAt(phase),
  metadata: { oriented: circle.sign === 1 },
});

// --- The closing angle in closed form --------------------------------------
const wrap = (angle) => Math.atan2(Math.sin(angle), Math.cos(angle));
for (const [n, m] of [[7, 3], [9, 4], [11, 5], [13, 6], [20, 7], [31, 12], [60, 29]]) {
  const upper = F.torsionLimitModulus(n, m);
  let previous = 0;
  for (let index = 1; index < 12; index += 1) {
    const family = F.ellipticFamily(n, m, 1e-3 + ((upper - 2e-3) * index) / 12);
    const lift = F.closingAngleLift(family);
    near(wrap(lift - F.closingAngle(family)), 0, 1e-9, `lift mod 2π, N=${n}, m=${m}`);
    near(F.closingAngleLift(family, 0.7), lift, 1e-11, "phase independence");
    assert.ok(lift < previous && lift > -m * Math.PI, "Θ decreases from 0 to −mπ");
    previous = lift;
  }
}
near(F.closingModuli(9, 3)[0], 0.7271056052008957, 1e-13);
near(F.closingModuli(13, 6)[1], 0.8275542333103058, 1e-13);

// --- The complete list of critical circles ---------------------------------
const counts = {
  6: 1, 7: 2, 8: 3, 9: 4, 10: 6, 11: 8, 12: 10, 13: 12, 14: 15, 15: 18, 16: 21,
  17: 24, 18: 28, 19: 32, 20: 36, 21: 40, 22: 45, 23: 50, 24: 55, 25: 60, 26: 66,
  27: 72, 28: 78, 29: 84, 30: 91,
};
for (const [n, count] of Object.entries(counts)) {
  assert.equal(F.criticalCircles(Number(n)).length, count, `number of circles, N=${n}`);
}
for (const n of [3, 4, 5]) assert.equal(F.criticalCircles(n).length, 0);

// [m, j, sigma, mu, k, inertia] from critical_circles(11) in Python.
const census11 = [
  [3, 1, -1, 0.7596483962319779, 0.6936642931677194, [5, 0, 1]],
  [4, 1, 1, 1.0966766050954393, 0.5892564159258352, [4, 1, 1]],
  [5, 1, -1, 1.4140878357959665, 0.5457339915717961, [3, 2, 1]],
  [5, 2, -1, 1.3118592057233633, 0.9157749012505962, [3, 2, 1]],
  [6, 1, 1, 1.7275048177938268, 0.5457339915717961, [2, 3, 1]],
  [6, 2, 1, 1.8297334478664298, 0.9157749012505962, [2, 3, 1]],
  [7, 1, -1, 2.044916048494354, 0.5892564159258352, [1, 4, 1]],
  [8, 1, 1, 2.3819442573578153, 0.6936642931677194, [0, 5, 1]],
];
F.criticalCircles(11).forEach((entry, index) => {
  const [m, j, sigma, mu, k, inertia] = census11[index];
  assert.deepEqual([entry.winding, entry.level, entry.sign], [m, j, sigma]);
  near(entry.torsionAngle, mu, 1e-11, "torsion angle");
  near(entry.modulus, k, 1e-11, "modulus");
  assert.deepEqual([...entry.inertia], inertia);
});

for (const n of [6, 7, 8, 10, 11, 12, 17]) {
  const circles = F.criticalCircles(n);
  for (const entry of circles) {
    // Each entry is the circle that criticalCircle builds, and it is closed.
    const circle = F.criticalCircle(n, entry.base, entry.level, { mirror: entry.mirror });
    assert.equal(circle.winding, entry.winding);
    assert.equal(circle.sign, entry.sign);
    near(circle.torsionAngle, entry.torsionAngle, 1e-12);
    const model = modelOf(circle, 0.37);
    assert.equal(model.sign, entry.sign);
    const diagnostics = model.diagnostics();
    assert.ok(diagnostics.closure < 1e-9 && diagnostics.monodromy < 1e-9, "closed");
    assert.ok(diagnostics.criticality < 1e-8, "critical");
    // Mirror duality exchanges Γ_{m,j} and Γ_{N−m,j}.
    const dual = circles.find((other) =>
      other.winding === n - entry.winding && other.level === entry.level);
    near(dual.torsionAngle, Math.PI - entry.torsionAngle, 1e-12, "mirror");
    // The level is the number of turns about the axis.
    if (!entry.mirror) {
      const family = F.ellipticFamily(n, entry.base, entry.modulus);
      near(-F.closingAngleLift(family) / (2 * Math.PI), entry.level, 1e-9, "turns");
    }
  }
  const angles = circles.map((entry) => entry.torsionAngle);
  assert.equal(Math.min(...angles), circles[0].torsionAngle, "Γ_{3,1} is the minimum");
  assert.equal(Math.max(...angles), circles.at(-1).torsionAngle, "Γ_{N−3,1} is the maximum");
}

// --- Flow constants --------------------------------------------------------
const principal = F.criticalCircle(9, 3, 1);
const phase = 0.4;
const kappa9 = principal.family.curvatures(phase);
const lambda9 = principal.family.multiplier;
near(lambda9, 1.5112203335723147, 1e-12, "multiplier");
const invariant9 = S.stationaryInvariant(kappa9, lambda9, -1);
near(invariant9, 1.5112203335723153, 1e-12, "invariant");
const beta9 = [1, 1.5112203335723147, 1.2613462294577875, -1.184094182489039,
  -7.226459623230413, -15.556950204158065];
S.flowProportionality(lambda9, invariant9, 6).forEach((value, index) =>
  near(value, beta9[index], 1e-10, `beta[${index + 1}]`));
near(S.sineGordonProportionality(kappa9, lambda9, principal.torsionAngle),
  -0.5489558363614112, 1e-11, "sine–Gordon constant");
assert.deepEqual(S.flowProportionality(0.3, 1.2, 1), [1]);
// J = 1 gives beta[j] = lambda^(j−1).
S.flowProportionality(0.7, 1, 5).forEach((value, index) => near(value, 0.7 ** index, 1e-14));

// The Lax vector has constant length (lambda − 2 cos nu)² + 4 (J − 1).
for (const angle of [0, 0.4, principal.torsionAngle, 2.2]) {
  for (const vector of S.stationaryLaxVector(kappa9, lambda9, angle, -1)) {
    near(vector.reduce((sum, value) => sum + value * value, 0),
      (lambda9 - 2 * Math.cos(angle)) ** 2 + 4 * (invariant9 - 1), 1e-11, "Lax length");
  }
}

// Every flow is the predicted multiple of X(1), for both signs and mirrors.
for (const [n, m, j, mirror] of [
  [9, 3, 1, false], [11, 5, 2, false], [11, 5, 2, true], [10, 4, 1, false],
  [12, 5, 1, true], [8, 4, 1, false], [6, 3, 1, false],
]) {
  const circle = F.criticalCircle(n, m, j, { mirror });
  const model = modelOf(circle, 0.83);
  const constants = S.flowConstants(model.curvatures, model.torsionAngle, model.sign, 6);
  assert.ok(constants.residual < 1e-8, "critical");
  for (const row of constants.rows) {
    const scale = Math.max(1, Math.abs(row.predicted));
    near(row.ratio, row.predicted, 1e-7 * scale, `X(${row.order}) on N=${n}, m=${m}`);
    assert.ok(row.transverse < 1e-7 || Math.abs(row.predicted) < 1e-6, "parallel");
  }
  if (model.sign === -1) {
    near(constants.sineGordon.ratio, constants.sineGordon.predicted, 1e-8, "sine–Gordon");
    assert.ok(constants.sineGordon.transverse < 1e-8);
  } else {
    assert.equal(constants.sineGordon, null);
  }
}

// A generic ring has independent fields. (The principal K9 cannot be used: at
// minimum torsion its fibre is the phase circle, so every edit stays critical.)
const generic = new K.Model(JSON.parse(fs.readFileSync(path.join(
  __dirname, "..", "data", "kaleidocycles", "generic_k15_noncritical.json"), "utf8")));
assert.equal(generic.sign, -1);
const scattered = S.flowConstants(generic.curvatures, generic.torsionAngle, -1, 3);
assert.ok(scattered.residual > 1e-3 && scattered.rows[1].transverse > 1e-3);

// --- The closing defect ----------------------------------------------------
const ring = modelOf(principal, phase);
const mu = ring.torsionAngle;
const area = S.vectorArea(ring.configuration.vertices);
const areaSquared = area.reduce((sum, value) => sum + value * value, 0);
near(areaSquared, 24.64582535918998, 1e-9, "|A|²");
assert.ok(S.closingDefect(ring.curvatures, -1, mu) < 1e-24, "closed");
// D(nu) = |A|² (nu − mu)⁴ + O((nu − mu)⁵): the symmetric part removes the fifth order.
for (const step of [0.02, 0.01]) {
  const quartic = 0.5 * (S.closingDefect(ring.curvatures, -1, mu + step) +
    S.closingDefect(ring.curvatures, -1, mu - step)) / step ** 4;
  near(quartic, areaSquared, 40 * step * step * areaSquared, "quartic coefficient");
}
// 0 ≤ D ≤ 4 and D = 3 − tr(F[N] H).
const curve = S.closingDefectCurve(ring.curvatures, -1, 91);
assert.ok(curve.values.every((value) => value >= 0 && value <= 4 + 1e-12));
for (const angle of [0.3, 1.1, 2.5]) {
  const frame = K.reconstruct(ring.curvatures, angle, -1, [1, 0, 0, 0, 1, 0, 0, 0, 1]).frames.at(-1);
  near(S.closingDefect(ring.curvatures, -1, angle), 3 - (frame[0] - frame[4] - frame[8]), 1e-12);
}
// A chain whose frame closes but whose centre line does not has a double zero.
const open = F.ellipticFamily(9, 3, 0.5);
const openMu = Math.acos(open.torsionCosine);
assert.ok(S.closingDefect(open.curvatures(0), -1, openMu) > 1e-3);

// Every flow preserves the whole curve; an edit does not.
const before = S.closingDefectCurve(generic.curvatures, -1, 61).values;
for (const [kind, order] of [["hierarchy", 1], ["hierarchy", 2], ["hierarchy", 3], ["negative", 1]]) {
  let time = 0;
  while (time < 0.05) time += generic.advanceFlow(kind, order, 0.002);
}
const after = S.closingDefectCurve(generic.curvatures, -1, 61).values;
assert.ok(Math.max(...after.map((value, index) => Math.abs(value - before[index]))) < 1e-7,
  "the closing defect is conserved at every angle");
generic.dragVertex(5, generic.configuration.vertices[5].map((x) => x + 0.1));
generic.project(12);
const edited = S.closingDefectCurve(generic.curvatures, -1, 61).values;
assert.ok(Math.max(...edited.map((value, index) => Math.abs(value - before[index]))) > 1e-3);
assert.ok(S.closingDefect(generic.curvatures, -1, generic.torsionAngle) < 1e-12);

// --- The axis vector -------------------------------------------------------
for (const [n, m, j, mirror] of [[9, 3, 1, false], [11, 5, 2, true], [10, 5, 2, false], [6, 3, 1, false]]) {
  const circle = F.criticalCircle(n, m, j, { mirror });
  const model = modelOf(circle, 0.6);
  const geometry = A.axisGeometry(circle, model);
  near(geometry.pairing, n, 1e-7, `⟨V, A⟩ = N for N=${n}, m=${circle.winding}`);
  assert.ok(geometry.heightError < 1e-8, "⟨V, B[n]⟩ = kappa[n]");
}

console.log("Closing angle, critical circles, flow constants, closing defect and axis pairing passed.");
