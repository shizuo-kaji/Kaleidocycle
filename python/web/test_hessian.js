"use strict";

const assert = require("node:assert/strict");
require("./sim.js");
require("./families.js");
require("./studio-format.js");
require("./hessian-lab.js");
const { Model } = global.Kaleidocycle;
const { criticalCircle } = global.KaleidocycleFamilies;
const { measure } = global.KaleidocycleHessianLab;
const near = (a, b, epsilon) => assert.ok(Math.abs(a - b) < epsilon, a + " differs from " + b);
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0]];

// NumPy/SciPy torsion_hessian at the Jacobi phase ω = .37 of Γ_{5,2}, divided
// by sin(mu) to obtain Hess(mu). The Python result includes three additional
// rotation zero modes. The mirror circle Γ_{6,2} at −ω is the mirror image of
// that ring, where the torsion and so the spectrum change sign.
const reference = [-0.06401101028544892, -0.06290370141475274, 0,
  0.05158328899676104, 0.0523035060351421, 0.23876758611353263];
for (const [n, m, j] of [[7, 3, 1], [8, 4, 1], [11, 5, 2], [60, 3, 1]]) {
  for (const winding of new Set([m, n - m])) {
    const circle = criticalCircle(n, winding, j);
    const mirror = winding !== m;
    const phase = (mirror ? -0.37 : 0.37) / circle.family.phasePeriod;
    const model = new Model({ n, hinges: circle.binormals(phase) });
    const measured = measure(model), b = model.binormals;
    assert.deepEqual(measured.inertia, circle.inertia);
    near(measured.stationarityError, 0, 1e-9);
    if (n === 11) {
      const expected = mirror ? reference.map(v => -v).reverse() : reference;
      measured.modes.forEach((mode, i) => near(mode.value, expected[i], 1e-10));
    }

    const delta = 2e-6, plus = circle.binormals(phase + delta), minus = circle.binormals(phase - delta);
    const phaseVector = plus.slice(0, n).flatMap((hinge, i) =>
      hinge.map((x, a) => (x - minus[i][a]) / (2 * delta)));
    for (const { value, vector, profile } of measured.modes) {
      near(dot(vector, vector), 1, 2e-10);
      const rotation = [0, 0, 0], closure = [0, 0, 0];
      near(vector.at(-1), 0, 1e-9);
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n, seam = j ? 1 : circle.sign;
        const vi = vector.slice(3 * i, 3 * i + 3);
        const next = vector.slice(3 * j, 3 * j + 3).map(x => seam * x);
        near(dot(vi, b[i]), 0, 1e-9);
        near(dot(vi, b[i + 1]) + dot(next, b[i]), 0, 1e-9);
        const spin = cross(b[i], vi), first = cross(vi, b[i + 1]), second = cross(b[i], next);
        for (let k = 0; k < 3; k++) { rotation[k] += spin[k]; closure[k] += first[k] + second[k]; }
        near(dot(vi, vi), dot(profile[i], profile[i]), 1e-9);
      }
      near(Math.hypot(...rotation), 0, 1e-8);
      near(Math.hypot(...closure), 0, 1e-8);
      const component = dot(phaseVector, vector);
      if (Math.abs(value) <= measured.cutoff) assert.ok(Math.abs(component) > 1e-3);
      else near(component, 0, 2e-8);
    }
  }
}
console.log("Torsion Hessian spectrum, tangent eigenmodes, mirror duals and phase kernel passed.");
