"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

require("./sim.js");

const K = global.Kaleidocycle;
const fixture = (name) =>
  JSON.parse(
    fs.readFileSync(
      path.join(__dirname, "..", "data", "kaleidocycles", name),
      "utf8",
    ),
  );
const close = (actual, expected, tolerance = 2e-11) => {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, index) => {
    assert.ok(
      Math.abs(value - expected[index]) < tolerance,
      `${value} != ${expected[index]} at ${index}`,
    );
  });
};

assert.deepEqual(K.twistedShift([1, 2, 3, 4], 1, -1), [2, 3, 4, -1]);
assert.deepEqual(K.twistedShift([1, 2, 3, 4], -1, -1), [-4, 1, 2, 3]);

// Opposite sides constrain the square at small torsion; the joints dominate at large torsion.
const square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]];
close([K.knotDisplayHalfWidth(square, 0.5), K.knotDisplayHalfWidth(square, -3)], [0.375, 0.25]);
const sharpSeam = [[0, 0, 0], [2, 0, 0], [2, 0.2, 0], [0, 0, 0]];
close([K.knotDisplayHalfWidth(sharpSeam, 1)], [0.75 * 0.2 / (Math.sqrt(1.01) + 1)]);
assert.equal(K.knotDisplayHalfWidth(sharpSeam, 0), Infinity);
assert.equal(K.knotDisplayHalfWidth(
  [[-1, 0, 0], [1, 0, 0], [-1, -1e-9, 0], [1, 1e-9, 0], [-1, 0, 0]], 1,
), 0);

// Library ribbons must remain visible at contact and distinguish a crowded
// knot from an open ring. Fitting uses model units and is independent of pose.
const fitted = {};
for (const { name } of fixture("catalog.json").samples) {
  const ring = new K.Model(fixture(name + ".json"));
  const { vertices } = ring.configuration;
  const fit = K.ribbonHalfWidths(vertices, ring.torsionAngle);
  assert.ok(fit.display > 0 && Number.isFinite(fit.display), name);
  const transformed = vertices.map(([x, y, z]) => [5 - 2 * z, 2 * y + 3, 2 * x]);
  close([K.ribbonHalfWidths(transformed, ring.torsionAngle).display], [2 * fit.display]);
  fitted[name] = fit;
}
assert.equal(fitted.analytic_k10_transverse_contact.clearance, 0);
assert.ok(fitted.analytic_k10_transverse_contact.display >= 0.05);
assert.ok(fitted.torus_knot_k15_sl10.display > fitted.torus_knot_k15_sl10.clearance);
assert.ok(fitted.elliptic_k11_m5_cinquefoil.display < fitted.mobius_k9_oriented.display);
assert.ok(fitted.mobius_k9_oriented.display < fitted.principal_k48_continuum.display);

// An obtuse twist must follow the signed hinge directions through the midpoint.
const xyz = (values, vertex) => values.slice(3 * vertex, 3 * vertex + 3);
for (const angle of [-3 * Math.PI / 4, 3 * Math.PI / 4]) {
  const ribbon = K.ribbonPlateMesh(
    [2, 1, 0], [2, 1, 3], [1, 0, 0], [Math.cos(angle), Math.sin(angle), 0], 0.6,
  );
  const columns = ribbon.fractions.findIndex((t) => t > 0);
  ribbon.fractions.forEach((t, i) => {
    const offset = 0.6 * (2 * (i % columns) / (columns - 1) - 1);
    const cos = Math.cos(t * angle), sin = Math.sin(t * angle);
    close(xyz(ribbon.positions, i), [2 + offset * cos, 1 + offset * sin, 3 * t]);
    const normal = [-3 * sin, 3 * cos, -offset * angle];
    close(xyz(ribbon.normals, i), normal.map((x) => x / Math.hypot(...normal)));
  });
  const strips = ribbon.fractions.length / columns - 1;
  assert.equal(ribbon.indices.length, 6 * strips * (columns - 1));
  assert.equal(ribbon.boundary.length, 4 * strips);
  for (let row = 0; row < strips; row += 1) {
    const a = row * columns;
    assert.deepEqual(ribbon.boundary.slice(4 * row, 4 * row + 4), [
      a, a + columns, a + columns - 1, a + 2 * columns - 1,
    ]);
  }
}

for (const name of ["generic_k9_oriented.json", "generic_k8_nonoriented.json"]) {
  const ring = new K.Model(fixture(name));
  const points = ring.displayVertices();
  const binormals = ring.binormals;
  const plates = points.slice(0, -1).map((point, i) =>
    K.ribbonPlateMesh(point, points[i + 1], binormals[i], binormals[i + 1], 0.7));
  for (let i = 0; i < plates.length; i += 1) {
    const plate = plates[i], next = plates[(i + 1) % ring.n];
    const seam = plate.fractions.indexOf(1);
    const columns = plate.fractions.length - seam;
    for (let j = 0; j < columns; j += 1) {
      const nextColumn = i === ring.n - 1 && ring.sign === -1 ? columns - 1 - j : j;
      close(xyz(plate.positions, seam + j), xyz(next.positions, nextColumn));
    }
  }
  const first = plates[0];
  const midColumn = Math.floor(first.fractions.findIndex((t) => t > 0) / 2);
  const incoming = xyz(first.normals, first.fractions.indexOf(1) + midColumn);
  const outgoing = xyz(plates[1].normals, midColumn);
  assert.ok(Math.hypot(...incoming.map((x, i) => x - outgoing[i])) > 0.01);
}

// X(j) on an anti-oriented ring: the mKdV hierarchy for j ≥ 1 and the
// negative hierarchy for j ≤ −1, where X(−1) is the sine–Gordon flow.
const curvature = [0.3, -0.8, 1.2, 0.1, -0.4, 0.7];
const X = (flow, kappa = curvature, torsionAngle = 0.9) =>
  K.flowField(kappa, torsionAngle, flow, -1);
close(X(1), [
  -0.051125, 0.522, 0.612, -0.802, 0.312, 0.056125,
]);
close(X(3), [
  -0.13461755703125017,
  -0.0737350375,
  1.801762,
  -1.249866875,
  1.391550875,
  -1.50937488671875,
]);
close(X(6), [
  4.7471517791455025,
  5.211505936536689,
  -7.149141846059457,
  7.973489671670534,
  -9.288617134987161,
  6.641183653821565,
]);
close(X(-1), [
  -0.26179078142996653,
  -0.4472046829537062,
  -0.36055696628005324,
  0.12783813768758465,
  0.01704436532360291,
  0.12882146645625406,
]);

// Reference fields from Python's negative_hierarchy_field on even and odd rings.
close(X(-2), [
  -0.8764073399583182, -0.8949381626115309, -0.7403738681816987,
  -0.2627938127994727, 0.21267503506546753, 0.6433863593716656,
]);
close(X(-4, [...curvature, 0.25]), [
  -9.724300670831056, -4.511009857111133, -5.655281256432529,
  -11.127832892957205, 0.8667531492118786, 7.932890635944651, 4.990248980448191,
]);
close(X(-1, curvature, 1e-9), [
  -3.459271644043029e-19, -5.909308457596924e-19, -4.764356035387866e-19,
  1.6892376512051982e-19, 2.252221767802123e-20, 1.7022312383271335e-19,
], 1e-32);
const oriented = new K.Model(fixture("generic_k9_oriented.json"));
assert.throws(() => oriented.vectorField(-1), /anti-oriented/);
assert.throws(() => oriented.advanceFlow(-2, 0.001), /anti-oriented/);

// A flow is a non-zero integer j: anything else is refused instead of
// running some other flow, even for an empty step.
const anti = new K.Model(fixture("generic_k8_nonoriented.json"));
const antiStart = anti.diagnostics();
for (const flow of [1, 2, 3, -1, -2]) {
  assert.deepEqual(anti.vectorField(flow), X(flow, anti.curvatures, anti.torsionAngle));
}
for (const flow of [0, -0, 1.5, NaN, Infinity, "1", "mkdv", undefined]) {
  assert.throws(() => K.flowField(curvature, 0.9, flow, -1), /non-zero integer/);
  assert.throws(() => anti.vectorField(flow), /non-zero integer/);
  assert.throws(() => anti.advanceFlow(flow, 0.001), /non-zero integer/);
  assert.throws(() => anti.advanceFlow(flow, 0), /non-zero integer/);
}
assert.equal(anti.advanceFlow(-1, 0), 0);
assert.deepEqual(anti.flowTimes, {});
for (const order of [2, 4]) {
  anti.restore();
  const start = anti.curvatures.slice();
  for (let step = 0; step < 40; step += 1) anti.advanceFlow(-order, 0.001);
  const end = anti.diagnostics();
  assert.ok(anti.curvatures.some((value, site) => Math.abs(value - start[site]) > 1e-4));
  assert.ok(end.closure < 1e-10 && end.monodromy < 1e-10);
  close([end.hamiltonian1, end.hamiltonian2], [antiStart.hamiltonian1, antiStart.hamiltonian2]);
}

// A small first derivative on a critical ring can conceal unstable RK stages.
for (const file of [
  "mobius_k8_nonoriented.json", "right_angle_k10_energy.json",
  "elliptic_dual_k16_1_half_twist.json", "principal_k48_continuum.json",
]) {
  const ring = new K.Model(fixture(file));
  const before = ring.diagnostics();
  for (const direction of [-1, 1]) {
    ring.restore();
    const requested = 0.0012 * direction;
    const accepted = ring.advanceFlow(-ring.n, requested);
    assert.ok(accepted / requested > 0 && accepted / requested < 1, file);
    assert.equal(ring.flowTime, accepted);
    const after = ring.diagnostics();
    assert.ok(after.closure < 1e-9 && after.monodromy < 1e-9, file);
    close([after.hamiltonian1, after.hamiltonian2], [before.hamiltonian1, before.hamiltonian2]);
  }
}

const continuum = new K.Model(fixture("principal_k48_continuum.json"));
continuum.advanceFlow(-2, 0.0012);
const localStep = continuum.advanceFlow(-48, 0.0012);
assert.ok(localStep > 0 && localStep < Number.EPSILON * continuum.flowTime);
const previousState = continuum.snapshot();
const previousTime = continuum.flowTime;
assert.throws(() => continuum.advanceFlow(-2, Number.MIN_VALUE), /precision/);
assert.deepEqual(continuum.snapshot(), previousState);
assert.equal(continuum.flowTime, previousTime);

// Even positive fields nearly vanish on this right-angle crossing, but their
// transverse derivatives grow rapidly. Check several steps in each direction.
const crossedRing = new K.Model(fixture("right_angle_k10_crossed.json"));
const crossedInitial = crossedRing.diagnostics();
for (const order of [6, 8, 10]) {
  for (const requested of [-0.008, 0.008]) {
    crossedRing.restore();
    let time = 0;
    for (let i = 0; i < 12; i += 1) {
      const step = crossedRing.advanceFlow(order, requested);
      assert.ok(step / requested > 0 && step / requested < 1);
      time += step;
    }
    assert.equal(crossedRing.flowTime, time);
    const result = crossedRing.diagnostics();
    assert.ok(result.closure < 1e-9 && result.monodromy < 1e-9);
    close([result.hamiltonian1, result.hamiltonian2],
      [crossedInitial.hamiltonian1, crossedInitial.hamiltonian2]);
  }
}
const crossedState = crossedRing.snapshot();
const crossedTime = crossedRing.flowTime;
assert.throws(() => crossedRing.advanceFlow(10, Infinity), /finite/);
assert.deepEqual(crossedRing.snapshot(), crossedState);
assert.equal(crossedRing.flowTime, crossedTime);

// Near a fold the curvature is large and so is its rate of change, while the
// ring turns slowly. The step is limited in 2 asinh(κ/2), so the first flow
// crosses this stretch in tens of steps and still conserves its integrals.
const folded = new K.Model(fixture("oscillation_k11_acute.json"));
const foldedInitial = folded.diagnostics();
assert.ok(Math.max(...folded.curvatures.map(Math.abs)) > 80);
for (const flow of [1, 2, -1]) {
  folded.restore();
  const rate = Math.max(...folded.vectorField(flow).map(Math.abs));
  let calls = 0;
  for (; folded.flowTime < 30 / rate; calls += 1) folded.advanceFlow(flow, 0.008);
  assert.ok(calls < 400, `X(${flow}): ${calls} steps`);
  const result = folded.diagnostics();
  assert.ok(result.closure < 1e-9 && result.monodromy < 1e-9);
  for (const name of ["hamiltonian1", "hamiltonian2"]) {
    const drift = Math.abs(result[name] - foldedInitial[name]);
    assert.ok(drift < 1e-10 * Math.max(1, Math.abs(foldedInitial[name])), `${name}: ${drift}`);
  }
}

const model = new K.Model(fixture("generic_k15_noncritical.json"));
const annotated =new K.Model({ ...model.toJSON(), comment: String.raw`曲率 $\kappa_n$` });
assert.equal(annotated.toJSON().comment, String.raw`曲率 $\kappa_n$`);
annotated.comment = "";
assert.equal(annotated.toJSON().comment, "");
const initial = model.diagnostics();
assert.ok(initial.closure < 1e-12);
assert.ok(initial.monodromy < 1e-12);

for (let index = 0; index < 80; index += 1) {
  model.advanceFlow(3, 0.001);
  if (index % 12 === 0) model.project(2);
}
const evolved = model.diagnostics();
assert.ok(evolved.closure < 1e-7);
assert.ok(evolved.monodromy < 1e-7);
assert.ok(Math.abs(evolved.hamiltonian1 - initial.hamiltonian1) < 1e-9);
assert.ok(Math.abs(evolved.hamiltonian2 - initial.hamiltonian2) < 1e-9);

model.restore();
const originalTorsion = model.torsionAngle;
assert.equal(model.setTorsion(originalTorsion + 0.1), true);
assert.ok(Math.abs(model.torsionAngle - originalTorsion - 0.1) < 1e-12);

const vertex = model.displayVertices()[7];
const target = [vertex[0] + 0.08, vertex[1] - 0.05, vertex[2] + 0.03];
assert.equal(model.dragVertex(7, target), true);
const edited = model.diagnostics();
assert.ok(edited.closure < 1e-6);
assert.ok(edited.monodromy < 1e-6);

// The analytic Jacobians agree with central differences, on closed rings
// and away from closure.
const centralDifferences = (f, x, h = 1e-6) => {
  const columns = x.map((_, i) => {
    const plus = x.slice(), minus = x.slice();
    plus[i] += h;
    minus[i] -= h;
    const [a, b] = [f(plus), f(minus)];
    return a.map((value, row) => (value - b[row]) / (2 * h));
  });
  return columns[0].map((_, row) => columns.map((column) => column[row]));
};
const agree = (analytic, numeric, tolerance) => {
  assert.equal(analytic.length, numeric.length);
  analytic.forEach((row, i) => close(Array.from(row), numeric[i], tolerance));
};
const dotted = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
// The constraints |B[n]|² − 1, <B[n], B[n+1]> − c and Σ B[n] × B[n+1].
function constraints(x, n, sign, cosine) {
  const b = Array.from({ length: n }, (_, i) => x.slice(3 * i, 3 * i + 3));
  const c = x.length > 3 * n ? x[3 * n] : cosine;
  const next = (i) => (i + 1 < n ? b[i + 1] : b[0].map((value) => sign * value));
  const sum = [0, 0, 0];
  b.forEach((bi, i) => {
    const nb = next(i);
    [bi[1] * nb[2] - bi[2] * nb[1], bi[2] * nb[0] - bi[0] * nb[2], bi[0] * nb[1] - bi[1] * nb[0]]
      .forEach((value, axis) => { sum[axis] += value; });
  });
  return [...b.map((bi) => dotted(bi, bi) - 1), ...b.map((bi, i) => dotted(bi, next(i)) - c), ...sum];
}
for (const file of ["generic_k9_oriented.json", "generic_k8_nonoriented.json", "generic_k15_noncritical.json"]) {
  const ring = new K.Model(fixture(file));
  const shaken = ring.curvatures.map((value, i) => value + 0.05 * Math.sin(3 * i + 1));
  for (const kappa of [ring.curvatures, shaken]) {
    agree(ring.closureJacobian(kappa), centralDifferences((q) => ring.residual(q), kappa), 1e-8);
    for (const index of [0, 4, ring.n - 1]) {
      agree(ring.vertexJacobian(index, kappa),
        centralDifferences((q) => ring.displayVertices(q)[index], kappa), 1e-8);
    }
  }
  const b = ring.binormals.slice(0, ring.n), c = Math.cos(ring.torsionAngle);
  const x = b.flat().map((value, i) => value + 0.03 * Math.cos(5 * i));
  for (const free of [false, true]) {
    const packed = free ? [...x, c + 0.02] : x;
    const unpacked = Array.from({ length: ring.n }, (_, i) => packed.slice(3 * i, 3 * i + 3));
    const jacobian = K.constraintJacobian(unpacked, ring.sign, free);
    assert.equal(jacobian.length, 2 * ring.n + 3);
    assert.equal(jacobian[0].length, 3 * ring.n + (free ? 1 : 0));
    agree(jacobian, centralDifferences((y) => constraints(y, ring.n, ring.sign, c), packed), 1e-8);
  }
}

// Check standard normalisation and the K12 jump against the certified example.
const crossing = new K.Model(fixture("counterexample_k12_self_crossing.json"));
const twist = 12 * 1.2 / (2 * Math.PI);
close([crossing.diagnostics().writhe, crossing.diagnostics().linking], [4.5 - twist, 4.5]);
for (let index = 0; index < 40; index += 1) {
  crossing.advanceFlow(1, 0.0001);
}
close([crossing.diagnostics().writhe, crossing.diagnostics().linking], [2.5 - twist, 2.5]);
crossing.restore();
close([crossing.diagnostics().linking], [4.5]);

const certificate = JSON.parse(fs.readFileSync(
  path.join(__dirname, "..", "data", "counterexamples", "mkdv_self_crossing_k12.json"),
  "utf8",
));
crossing.curvatures = certificate.center.slice(0, certificate.n).map(
  (angle) => 2 * Math.tan(Number(angle) / 2),
);
crossing.update();
assert.ok(Number.isNaN(crossing.diagnostics().writhe));
assert.ok(Number.isNaN(crossing.diagnostics().linking));

close([K.gaussWrithe([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]])], [0]);
assert.ok(Number.isNaN(K.gaussWrithe(
  [[0, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]],
)));

// ---------------------------------------------------------------------------
// Exact families (families.js), checked against src/kaleidocycle/elliptic.py.
// ---------------------------------------------------------------------------
require("./families.js");
const F = global.KaleidocycleFamilies;

close([F.ellipticK(0.7), F.ellipticK(0.999)], [1.8456939983747234, 4.49559639584215], 1e-13);
const jacobi = F.jacobiFunctions(1.3, 0.8);
close(
  [jacobi.sn, jacobi.cn, jacobi.dn],
  [0.9055026584496213, 0.4243405890798904, 0.6893776604634267],
  1e-14,
);
const far = F.jacobiFunctions(-7.1, 0.95);
close(
  [far.sn, far.cn, far.dn],
  [0.9751280297859277, -0.2216423369435876, 0.3766106826512598],
  1e-13,
);

// Closing moduli k_{N,m,j} and the torsion branch c_m(k).
close(F.closingModuli(9, 3), [0.7271056052008956], 1e-12);
close(F.closingModuli(13, 6), [0.46793299962768586, 0.8275542333103058], 1e-12);
close(F.closingModuli(11, 5), [0.5457339915717958, 0.9157749012505968], 1e-12);
close([F.ellipticFamily(10, 4, 0.7).torsionCosine], [0.3662931248373162], 1e-13);

// Minimum torsion mu_N / pi from the paper's table.
const paperMinimum = { 7: 0.40455, 8: 0.34427, 9: 0.30101, 12: 0.22043, 21: 0.12369 };
Object.entries(paperMinimum).forEach(([n, value]) => {
  const circle = F.criticalCircle(Number(n), 3, 1);
  assert.ok(Math.abs(circle.torsionAngle / Math.PI - value) < 6e-6, `mu_${n}`);
});

const exact = (hinges) => new K.Model({ n: hinges.length - 1, hinges });
for (const [n, m, level, selfLinking] of [
  [9, 3, 1, 1.5],
  [11, 4, 1, 2],
  [11, 5, 2, 7.5],
  [17, 7, 3, 17.5],
]) {
  const circle = F.criticalCircle(n, m, level);
  for (const phase of [0.02, 0.17]) {
    const ring = exact(circle.binormals(phase));
    const d = ring.diagnostics();
    assert.ok(d.closure < 1e-12 && d.monodromy < 1e-12, `closure ${n},${m},${level}`);
    assert.ok(d.criticality < 1e-11, `criticality ${n},${m},${level}`);
    assert.equal(ring.sign, m % 2 === 0 ? 1 : -1);
    close([ring.torsionAngle, d.linking], [circle.torsionAngle, selfLinking], 1e-10);
  }
  assert.deepEqual(circle.inertia, [n - m - 3, m - 3, 1]);

  // Mirror duality: mu* = pi - mu, sigma* = (-1)^N sigma, SL* = N/2 - SL.
  const mirror = F.criticalCircle(n, n - m, level);
  const dual = exact(mirror.binormals(0.02));
  close(
    [dual.torsionAngle, dual.diagnostics().linking],
    [Math.PI - circle.torsionAngle, n / 2 - selfLinking],
    1e-10,
  );
  assert.equal(dual.sign, (n % 2 === 0 ? 1 : -1) * circle.sign);
  assert.deepEqual(mirror.inertia, [m - 3, n - m - 3, 1]);
}

// Γ_{m,j} is parametrised by (N, m, j) with 3 ≤ m ≤ N − 3. The mirror
// circle Γ_{N−m,j} at phase t is the mirror image of Γ_{m,j} at phase −t,
// and every circle recovers the phase, in turns, of its rings.
const turnsApart = (a, b) => Math.abs(a - b - Math.round(a - b));
for (const [n, m, level] of [[9, 3, 1], [11, 5, 2], [12, 6, 1], [16, 5, 2], [13, 4, 1]]) {
  const circle = F.criticalCircle(n, m, level);
  const mirror = F.criticalCircle(n, n - m, level);
  assert.deepEqual([mirror.n, mirror.winding, mirror.level, mirror.sign],
    [n, n - m, level, (n - m) % 2 === 0 ? 1 : -1]);
  close([mirror.torsionAngle], [Math.PI - circle.torsionAngle], 1e-12);
  assert.equal(mirror.rightAngle, 2 * m === n);
  const listed = F.criticalCircles(n).find((entry) =>
    entry.winding === n - m && entry.level === level);
  close([listed.torsionAngle, listed.modulus], [mirror.torsionAngle, circle.modulus], 1e-12);
  for (const t of [0, 0.13, 0.71]) {
    const ring = exact(mirror.binormals(t));
    const image = exact(F.mirrorBinormals(circle.binormals(-t)));
    close(ring.curvatures, image.curvatures, 1e-10);
    close([ring.torsionAngle, ring.sign], [image.torsionAngle, image.sign], 1e-12);
    for (const [owner, pose] of [[circle, exact(circle.binormals(t))], [mirror, ring], [mirror, image]]) {
      assert.ok(turnsApart(owner.phaseOf(pose), t) < 1e-8, `phase of Γ_{${owner.winding},${level}}`);
    }
  }
  if (2 * m !== n) assert.equal(circle.phaseOf(exact(mirror.binormals(0.2))), null);
}
for (const [n, m, level] of [[9, 2, 1], [9, 7, 1], [9, 3, 0], [9, 3, 2], [11, 8, 2], [10, 4.5, 1]]) {
  assert.throws(() => F.criticalCircle(n, m, level), RangeError, `Γ_{${m},${level}}, N=${n}`);
}

// Right-angle circles: the classical K6 and the energy minima of the paper.
for (const [n, level, energy] of [[6, 1, 3 * Math.log(4)], [8, 1, 4 * Math.log(2)]]) {
  const circle = F.criticalCircle(n, n / 2, level);
  const ring = exact(circle.binormals(0.05));
  const d = ring.diagnostics();
  assert.ok(d.closure < 1e-12 && d.criticality < 1e-11);
  close([ring.torsionAngle, d.hamiltonian1], [Math.PI / 2, energy], 1e-12);
  assert.equal(ring.sign, (n / 2) % 2 === 0 ? 1 : -1);
}
assert.equal(F.closingLevelCount(10, 5), 2);
assert.equal(F.closingLevelCount(9, 3), 1);
assert.equal(F.closingLevelCount(9, 6), 1);
assert.equal(F.closingLevelCount(17, 10), 3);

// Explicit torus-knot ring: SL = cells * turns, and its mirror.
const knot = exact(F.torusKnotBinormals(5, 2));
assert.equal(knot.sign, 1);
for (const [cells, turns] of [[5, 2], [15, 7]]) {
  for (const mirror of [false, true]) {
    const binormals = F.torusKnotBinormals(cells, turns);
    const generated = exact(mirror ? F.mirrorBinormals(binormals) : binormals);
    const width = K.knotDisplayHalfWidth(generated.displayVertices(), generated.torsionAngle);
    assert.ok(width > 0 && width < 0.7);
  }
}
close([knot.diagnostics().linking], [10], 1e-10);
assert.ok(knot.curvatures.every((value) => value > 0));
const knotMirror = exact(F.mirrorBinormals(F.torusKnotBinormals(5, 2)));
assert.equal(knotMirror.sign, -1);
close([knotMirror.diagnostics().linking], [7.5 - 10], 1e-10);
assert.throws(() => F.torusKnotBinormals(6, 2));

// Phase changes keep N, sigma and the frame gauge, so setBinormals applies.
const principal = F.criticalCircle(9, 3, 1);
const moving = exact(principal.binormals(0));
moving.setBinormals(principal.binormals(0.25));
close(moving.curvatures, principal.curvatures(0.25), 1e-10);

// The generic sample is far from the critical locus.
assert.ok(model.diagnostics().criticality > 0.1);

// Python references: the two Hamiltonians from the Cayley curvatures, and
// the common torsion angle.
const objectiveNames = ["e1", "e2", "torsion"];
for (const [file, sign, expected] of [
  ["generic_k9_oriented.json", 1, [4.460255464666299, -3.087348133081715, 1.5738397893045293]],
  ["generic_k15_noncritical.json", -1, [6.4928514643465665, -4.479670502119651, 1.2795247943569545]],
]) {
  const ring = new K.Model(fixture(file));
  close(objectiveNames.map((objective) => ring.optimizationValue(objective)), expected);
  const initialTorsion = ring.torsionAngle;
  for (const objective of objectiveNames) {
    for (const direction of ["min", "max"]) {
      ring.restore();
      for (let i = 0; i < 5; i += 1) {
        const before = ring.optimizationValue(objective);
        const result = ring.optimizeStep(objective, direction);
        const label = `${file}: ${direction} ${objective}, step ${i + 1}`;
        assert.equal(result.status, "advanced", label);
        close([result.value], [ring.optimizationValue(objective)]);
        assert.ok(direction === "min" ? result.value < before : result.value > before, label);
        if (objective !== "torsion") assert.equal(ring.torsionAngle, initialTorsion, label);
        assert.equal(ring.sign, sign, label);
        const binormals = ring.binormals;
        close(binormals.at(-1), binormals[0].map((x) => sign * x), 1e-7);
        for (let j = 0; j < ring.n; j += 1) {
          const cosine = dotted(binormals[j], binormals[j + 1]);
          close([cosine], [Math.cos(ring.torsionAngle)], 1e-11);
        }
        const diagnostics = ring.diagnostics();
        assert.ok(diagnostics.closure < 1e-7 && diagnostics.monodromy < 1e-7, label);
      }
    }
  }
}

// The free-torsion E1 descent compares different designs. Both sides of the
// K8 design space attain the same energy, at mirror-related torsions.
const designSeed = fixture("generic_k8_nonoriented.json");
const minAngle8 = F.criticalCircle(8, 3, 1).torsionAngle;
for (const mirror of [false, true]) {
  const ring = new K.Model({n: 8, hinges: mirror ? F.mirrorBinormals(designSeed.hinges) : designSeed.hinges});
  const before = ring.optimizationValue("e1");
  let result;
  for (let i = 0; i < 100; i++) {
    result = ring.optimizeStep("design-e1", "min");
    if (result.status !== "advanced") break;
  }
  assert.ok(["converged", "stationary"].includes(result.status));
  close([ring.torsionAngle], [mirror ? Math.PI - minAngle8 : minAngle8], 1e-8);
  assert.ok(ring.optimizationValue("e1") < before && ring.diagnostics().closure < 1e-8);
}
const designK7 = new K.Model(fixture("principal_k7_minimum.json"));
const minAngle7 = designK7.torsionAngle;
assert.ok(designK7.setTorsion(minAngle7 + 0.035));
for (let i = 0; i < 100; i++) {
  if (designK7.optimizeStep("design-e1", "min").status !== "advanced") break;
}
close([designK7.torsionAngle], [minAngle7], 1e-8);

// Compare both orders at exactly the same times without changing the visible pose.
const flowProbe = new K.Model(designSeed);
const originalProbe = flowProbe.snapshot();
for (const flow of [2, -1]) {
  const d = flowProbe.compareFlowComposition(flow);
  close([d.initialIntegral], [-4.963667109313032]); // Python spectral_integrals, I₃
  assert.ok(d.endpointError < 1e-10 && d.integralDrift < 1e-10);
  assert.ok(d.relativeTransverse > 0.01 && d.speeds.every((v) => v > 0));
  assert.ok(d.foldMargin >= d.energyBound && d.energyBound > 0);
}
assert.deepEqual(flowProbe.snapshot(), originalProbe);
assert.equal(flowProbe.flowTime, 0);
{
  // The record of the flows: one total per X(j), keyed by j, cleared with the pose.
  const steps = [flowProbe.advanceFlow(1, 0.01), flowProbe.advanceFlow(2, -0.004),
    flowProbe.advanceFlow(1, 0.01), flowProbe.advanceFlow(-1, 0.003)];
  assert.deepEqual(flowProbe.flowTimes, { 1: steps[0] + steps[2], 2: steps[1], "-1": steps[3] });
  assert.deepEqual(Object.keys(JSON.parse(JSON.stringify(flowProbe.flowTimes))), ["1", "2", "-1"]);
  close([flowProbe.flowTime], [steps[0] + steps[1] + steps[2] + steps[3]]);
  flowProbe.restore();
  assert.deepEqual(flowProbe.flowTimes, {});
  assert.deepEqual(flowProbe.snapshot(), originalProbe);
}
const resonantRing = exact(F.criticalCircle(8, 4, 1).binormals(0.05));
assert.equal(resonantRing.compareFlowComposition(2).relativeTransverse, null);

// At a torsion-critical configuration the first-order step must leave the
// entire ring in place, including the integration clock and reference state.
const torsionMinimum = new K.Model(fixture("principal_k7_minimum.json"));
const stationaryState = torsionMinimum.snapshot();
for (const direction of ["min", "max"]) {
  const result = torsionMinimum.optimizeStep("torsion", direction);
  assert.equal(result.status, "stationary");
  close([result.value], [stationaryState.torsionAngle]);
  assert.deepEqual(torsionMinimum.snapshot(), stationaryState);
  assert.deepEqual(torsionMinimum.initialState, stationaryState);
  assert.equal(torsionMinimum.flowTime, 0);
}

// Only the paper's functionals are offered.
assert.throws(() => torsionMinimum.optimizationValue("bending"), /Unknown/);

// A straight initial polygon has zero energy E1 but does not close. There
// is no feasible decreasing step. Preserve the input when reporting this.
const straight = new K.Model(fixture("generic_k9_oriented.json"));
straight.restore({ ...straight.snapshot(), curvatures: new Array(straight.n).fill(0) });
const infeasibleState = straight.snapshot();
const rejected = straight.optimizeStep("e1", "min");
assert.equal(rejected.status, "stalled");
assert.equal(rejected.value, 0);
assert.deepEqual(straight.snapshot(), infeasibleState);

// Horn alignment recovers a known rotation.
const cloud = [[1, 0.2, -0.3], [-0.4, 1.1, 0.5], [0.3, -0.9, 0.8], [-0.9, -0.4, -1]];
const angle = 2.1;
const [c, s] = [Math.cos(angle), Math.sin(angle)];
const rotation = [c, -s, 0, s, c, 0, 0, 0, 1];
const turned = cloud.map(([x, y, z]) => [c * x - s * y, s * x + c * y, z]);
close(K.bestRotation(cloud, turned), rotation, 1e-12);

// Every catalogue sample loads; the exact critical ones are critical.
const catalogue = fixture("catalog.json");
catalogue.samples.forEach((entry) => {
  const sample = new K.Model(fixture(entry.file));
  const d = sample.diagnostics();
  assert.ok(d.closure < 1e-6, entry.name);
  if (entry.kind === "critical") assert.ok(d.criticality < 1e-10, entry.name);
});

console.log("web/sim.js: all mathematical checks passed");
