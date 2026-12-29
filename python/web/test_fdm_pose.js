/* Flat right-angle circles and their moving socket and fork frames. */
"use strict";

const assert = require("node:assert/strict");
require("./sim.js");
require("./families.js");
const Print = require("./printmodel.js");
require("./fdm-pose.js");
const { criticalCircle } = globalThis.KaleidocycleFamilies;
const { Model } = globalThis.Kaleidocycle;
const { isCompatible, placements, plan } = globalThis.KaleidocycleFdmPose;
const cfg = { edge_length: 32, height: 4.6, clearance: 0.4 };
// Asymmetric outlines distinguish the two choices of bed normal.
const meshes = {
  socket: { positions: Float32Array.of(-6, -4, 0, 32, 7, 9, 35, -5, 1, -2, 5, 2) },
  fork: { positions: Float32Array.of(-7, -5, 0, 32, 9, 8, 30, -4, 3, -1, 4, 3) },
};
const near = (x, y) => assert.ok(Math.abs(x - y) < 1e-8, `${x} differs from ${y}`);
const same = (a, b) => a.forEach((x, i) => near(x, b[i]));
const times = (v, factor) => v.map((x) => x * factor);
const column = (m, i) => m.slice(4 * i, 4 * i + 3);
const dot = (u, v) => u.reduce((sum, x, i) => sum + x * v[i], 0);

assert.equal(isCompatible(null), false);
assert.equal(isCompatible(criticalCircle(7, 3)), false);
assert.equal(isCompatible(criticalCircle(10, 5, 2)), false);
const six = criticalCircle(6, 3);
assert.throws(() => plan({ ...six, binormals: () => six.binormals(0.125) }, 0, cfg, meshes),
  /No planar pose/);

function checkMovingPose(circle, parity, up, scale) {
  const n = circle.n;
  const model = new Model({ n, hinges: circle.binormals(0.087) });
  const points = model.displayVertices(), binormals = model.binormals;
  const frames = placements({ points, binormals }, cfg, parity, up, scale);
  frames.forEach((m, i) => {
    const v = i % 2 === parity ? i : (i + 1) % n;
    const h = i % 2 === parity ? (i + 1) % n : i;
    const origin = Print.transformPoint(m, [0, 0, cfg.height]);
    const far = Print.transformPoint(m, [cfg.edge_length, 0, cfg.height]);
    same(origin, times(points[v], cfg.edge_length * scale));
    same(far, times(points[h], cfg.edge_length * scale));
    // Both neighbours at v must use the very same axial direction, even
    // across an anti-oriented seam. The transverse axis at h is unoriented.
    same(column(m, 2), column(frames[v], 2));
    if (v === parity) same(column(m, 2), times(binormals[v], up * scale));
    near(Math.abs(dot(column(m, 2), binormals[v])), scale);
    near(Math.abs(dot(column(m, 1), binormals[h])), scale);
  });
}

for (const n of [6, 8, 10, 60]) {
  const circle = criticalCircle(n, n / 2);
  assert.ok(isCompatible(circle));
  for (const [current, expected] of [[0.99, 0], [0.26, 0.25], [1.49, 0.5], [-0.2, 0.75]]) {
    const result = plan(circle, current, cfg, meshes);
    const { matrices, phase, parity, up, angle, size } = result;
    assert.equal(phase, expected);
    assert.equal(parity, (4 * phase) % 2);
    assert.equal(Math.abs(up), 1);
    assert.ok(angle >= 0 && angle < 90);
    assert.equal(matrices.length, n);
    const parts = matrices.map((matrix, i) => {
      same(column(matrix, 2), [0, 0, 1]);
      const socket = i % 2 === parity;
      const next = matrices[(i + 1) % n];
      const hinge = [socket ? cfg.edge_length : 0, 0, cfg.height];
      same(Print.transformPoint(matrix, hinge), Print.transformPoint(next, hinge));
      if (socket) near(Math.abs(dot(column(matrix, 1), column(next, 1))), 1);
      return { matrix, ...(socket ? meshes.socket : meshes.fork) };
    });
    const { lo, hi } = Print.bounds(parts);
    same(lo, [-size[0] / 2, -size[1] / 2, 0]);
    same(hi, [size[0] / 2, size[1] / 2, size[2]]);
    for (const face of [1, -1]) {
      checkMovingPose(circle, parity, face, 1 / cfg.edge_length);
      checkMovingPose(circle, parity, face, 1);
    }
  }
}

// Independently compare the square to a yaw grid on both faces of K6.
const model = new Model({ n: 6, hinges: six.binormals(0) });
const display = { points: model.displayVertices(), binormals: model.binormals };
const { size } = plan(six, 0, cfg, meshes);
const side = Math.max(size[0], size[1]);
let sampled = Infinity;
for (const up of [1, -1]) {
  const frames = placements(display, cfg, 0, up, 1);
  const vertices = frames.flatMap((m, i) => {
    const { positions } = i % 2 === 0 ? meshes.socket : meshes.fork;
    return Array.from({ length: positions.length / 3 }, (_, j) =>
      Print.transformPoint(m, positions.slice(3 * j, 3 * j + 3)));
  });
  for (let k = 0; k < 900; k++) {
    const angle = k * Math.PI / 1800, c = Math.cos(angle), s = Math.sin(angle);
    const span = (values) => Math.max(...values) - Math.min(...values);
    sampled = Math.min(sampled, Math.max(
      span(vertices.map(([x, y]) => c * x - s * y)),
      span(vertices.map(([x, y]) => s * x + c * y)),
    ));
  }
}
assert.ok(side <= sampled + 1e-8 && side > sampled - 0.1);
console.log("FDM bed poses, square fit and moving hinge frames passed.");
