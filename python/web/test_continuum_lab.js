"use strict";

const assert = require("node:assert/strict");
require("./sim.js");
require("./families.js");
require("./continuum-lab.js");

const { branchLimit, compareSize, curveComparison } = global.KaleidocycleContinuumLab;
const near = (value, expected, tolerance) =>
  assert.ok(Math.abs(value - expected) < tolerance, `${value} differs from ${expected}`);

const principal = branchLimit(3, 1);
near(principal.k, 0.6309247559, 6e-11);
near(principal.C, 8.0934956856, 6e-11);
near(principal.A, 28.5637648365, 1e-8);
assert.throws(() => branchLimit(6, 3), RangeError);
assert.throws(() => compareSize(6, principal), RangeError);

// Opposite monodromy signs and a nonprincipal closing level.
for (const limit of [principal, branchLimit(4, 1), branchLimit(5, 2)]) {
  const coarse = compareSize(48, limit), fine = compareSize(96, limit);
  const next = compareSize(49, limit);
  assert.ok(coarse.total > next.total && next.total > fine.total && fine.total > limit.C);
  near((coarse.k - limit.k) / (fine.k - limit.k), 4, 0.1);
  near((coarse.total - limit.C) / (fine.total - limit.C), 4, 0.12);
  near((coarse.scaledGap - limit.A) / (fine.scaledGap - limit.A), 4, 0.15);
  for (const phase of [0.27, 1.1]) {
    const a = curveComparison(coarse, limit, phase), b = curveComparison(fine, limit, phase);
    for (const curve of [a, b]) {
      assert.ok(Math.hypot(...curve.smooth.at(-1)) < 1e-7);
      assert.ok(Math.hypot(...curve.polygon.at(-1)) < 1e-12);
      assert.equal(curve.aligned.length, curve.polygon.length);
    }
    near(a.curvatureError / b.curvatureError, 4, 0.3);
    near(a.positionError / b.positionError, 2, 0.25);
    near(a.alignedRms / b.alignedRms, 4, 0.3);
  }
}

console.log("Continuum branch constants, monotonicity, correction, curves and convergence verified.");
