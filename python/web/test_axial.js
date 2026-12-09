"use strict";

const assert = require("node:assert/strict");
require("./sim.js");
require("./families.js");
require("./studio-format.js");
require("./axial-lab.js");

const { criticalCircle } = global.KaleidocycleFamilies;
const { Model } = global.Kaleidocycle;
const { classifyCircle, axisGeometry, crossingDiagram, screwParameters, screwMonodromy } =
  global.KaleidocycleAxialLab;
const near = (a, b, tol) => assert.ok(Math.abs(a - b) < tol, a + " differs from " + b);

// Include a new three-edge branch as well as finite certified and one-turn
// cases, each with its mirror circle Γ_{N−m,j}.
for (const [n, m, j] of [[7, 3, 1], [12, 5, 2], [17, 7, 3], [24, 8, 3]]) {
  for (const winding of [m, n - m]) {
    const circle = criticalCircle(n, winding, j);
    const result = classifyCircle(circle);
    assert.equal(result.embedded, true);
    const screw = screwParameters(circle);
    const close = circle.torsionAngle;
    near(screwMonodromy(screw, close).theta, -2 * Math.PI * j, 1e-10);
    near(screwMonodromy(screw, close).rise, 0, 1e-10);
    for (const mu of [close, close - 0.17, close + 0.17]) {
      const delta = 1e-5;
      const slope = (screwMonodromy(screw, mu + delta).theta
        - screwMonodromy(screw, mu - delta).theta) / (2 * delta);
      near(slope, -screwMonodromy(screw, mu).rise, 3e-7);
    }
    for (const phase of [0.04, 0.11]) {
      const model = new Model({ n, hinges: circle.binormals(phase) });
      const geometry = axisGeometry(circle, model);
      near(geometry.turns, j, 1e-10);
      const { coordinates } = geometry;
      for (let i = 1; i < coordinates.length; i++) {
        const increment = coordinates[i].angle - coordinates[i - 1].angle;
        assert.ok(increment > 0 && increment < Math.PI);
      }
      const diagram = crossingDiagram(geometry.projected);
      assert.equal(diagram.exponent, result.exponent);
      near(diagram.exponent + circle.winding / 2, model.diagnostics().linking, 1e-8);
    }
  }
}

for (const circle of [criticalCircle(10, 5, 2), criticalCircle(18, 6, 2)]) {
  const model = new Model({ n: circle.n, hinges: circle.binormals(0.05) });
  assert.equal(classifyCircle(circle).embedded, false);
  assert.equal(crossingDiagram(axisGeometry(circle, model).projected).exponent, null);
}

const unresolved = criticalCircle(13, 5, 2);
assert.equal(classifyCircle(unresolved).embedded, null);
const altered = new Model({ n: 13, hinges: unresolved.binormals(0.05) });
altered.torsionAngle += 0.01;
assert.equal(axisGeometry(unresolved, altered), null);

// Differing height at a projected vertex still makes the diagram non-regular.
assert.equal(crossingDiagram([[0, 0, 0], [2, 0, 0], [2, 2, 0],
  [1, 0, 1], [0, 2, 0], [0, 0, 0]]).exponent, null);
console.log("Axial geometry, braid signs, all-phase classifications and screw variation passed.");
