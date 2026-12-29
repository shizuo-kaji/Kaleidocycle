/* Numerical checks of inclined-axis print orientations. */
"use strict";

const assert = require("node:assert/strict");
require("./sim.js");
require("./families.js");
require("./studio-format.js");
require("./fdm-search.js");

const { Model } = globalThis.Kaleidocycle;
const { criticalCircle } = globalThis.KaleidocycleFamilies;
const { cross, difference, dot, norm, unit } = globalThis.KaleidocycleFormat;
const { candidates } = globalThis.KaleidocycleFdmSearch;
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-8, `${a} differs from ${b}`);

function worstAxis(pose) {
  return Math.max(...pose.angles.map((angle) => Math.min(angle, 90 - angle)));
}

function checkPose(circle, pose) {
  const { n } = circle;
  const { points, binormals, up, spread, angles, phase } = pose;
  assert.equal(points.length, n + 1);
  assert.equal(binormals.length, n + 1);
  assert.equal(angles.length, n);
  assert.ok(phase >= 0 && phase < 1);
  near(norm(up), 1);
  const model = new Model({ n, hinges: circle.binormals(phase) });
  const original = model.displayVertices(), axes = model.binormals;
  const heights = original.map((p) => dot(p, up));
  near(spread, Math.max(...heights) - Math.min(...heights));
  for (let i = 0; i <= n; i++) {
    near(points[i][2], heights[i]);
    near(norm(points[i]), norm(original[i]));
    near(binormals[i][2], dot(axes[i], up));
    near(norm(binormals[i]), 1);
    if (i === n) break;
    const [x, y, z] = binormals[i];
    near(angles[i], Math.atan2(Math.abs(z), Math.hypot(x, y)) * 180 / Math.PI);
    // The axis order must give the positive unit tangent on both faces.
    const tangent = unit(cross(binormals[i], binormals[i + 1]));
    near(norm(difference(difference(points[i + 1], points[i]), tangent)), 0);
  }
  near(norm(difference(points[n], points[0])), 0);
  near(dot(binormals[n], binormals[0]), circle.sign);
}

// Upper bounds on the leading candidate allow small changes in the search.
for (const [n, maxAngle, maxHeight] of [
  [7, 30, 0.6], [8, 30, 0.9], [9, 30, 0.5],
  [10, 30, 1.05], [12, 33, 0.5], [15, 30, 0.7],
]) {
  const circle = criticalCircle(n, 3, 1);
  const poses = candidates(circle, -0.125);
  assert.deepEqual(poses, candidates(circle, 0.875), "repeatable across a period");
  assert.ok(poses.some((p) => p.phase === 0.875));
  assert.ok(worstAxis(poses[0]) <= maxAngle, `K${n} hinge elevations`);
  assert.ok(poses[0].spread <= maxHeight, `K${n} height in edge lengths`);
  const points = new Model({ n, hinges: circle.binormals(0) }).displayVertices();
  const area = points.slice(1).reduce((sum, p, i) => {
    const v = cross(points[i], p);
    return sum.map((value, j) => value + v[j]);
  }, [0, 0, 0]);
  assert.ok(poses.some((p) => p.phase === 0 && dot(p.up, unit(area)) > 1 - 1e-10));
  assert.equal(poses.length % 2, 0);
  for (let i = 0; i < poses.length; i += 2) {
    const a = poses[i], b = poses[i + 1];
    checkPose(circle, a);
    checkPose(circle, b);
    near(a.phase, b.phase);
    near(dot(a.up, b.up), -1);
    near(a.spread, b.spread);
    a.angles.forEach((angle, j) => near(angle, b.angles[j]));
  }
}
console.log("FDM phase search, build directions and hinge elevations passed.");
