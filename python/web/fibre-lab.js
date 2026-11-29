/* Fixed-torsion configuration spaces, in the labelled-hinge rotation quotient. */
(function (global) {
  'use strict';

  const K = global.Kaleidocycle;
  const F = global.KaleidocycleFamilies;
  const norm = (v) => Math.hypot(...v);
  const dot = (u, v) => u.reduce((sum, x, i) => sum + x * v[i], 0);
  const difference = (u, v) => u.map((x, i) => x - v[i]);
  const k8Offset = 0.01;
  // Two independent returns of the X¹,X² action at μ₈ + 0.01, obtained by
  // shooting on the full eight curvatures. Recheck both at the generated seed.
  const returns = [[3.320608519, 1.769807005], [1.199703365, -5.346354595]];
  const denseRankLimit = 120;

  function numericalRank(rows, relativeTolerance = 1e-9) {
    const matrix = rows.map((row) => Float64Array.from(row));
    const threshold = relativeTolerance * Math.max(...matrix.map(norm));
    let rank = 0;
    for (let col = 0; col < matrix[0].length && rank < matrix.length; col++) {
      let pivot = rank;
      for (let i = rank + 1; i < matrix.length; i++) {
        if (Math.abs(matrix[i][col]) > Math.abs(matrix[pivot][col])) pivot = i;
      }
      if (Math.abs(matrix[pivot][col]) <= threshold) continue;
      [matrix[rank], matrix[pivot]] = [matrix[pivot], matrix[rank]];
      const basis = matrix[rank];
      for (let i = rank + 1; i < matrix.length; i++) {
        const scale = matrix[i][col] / basis[col];
        if (scale === 0) continue;
        for (let j = col + 1; j < basis.length; j++) matrix[i][j] -= scale * basis[j];
      }
      rank++;
    }
    return rank;
  }

  // Differentiate |Bᵢ|², Bᵢ·Bᵢ₊₁ and Σ Bᵢ×Bᵢ₊₁ directly at fixed c.
  function fixedTorsionRank(model) {
    const n = model.n;
    const hinges = model.hinges();
    const rows = Array.from({ length: 2 * n + 3 }, () => new Float64Array(3 * n));
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const seam = j === 0 ? model.sign : 1;
      for (let axis = 0; axis < 3; axis++) {
        rows[i][3 * i + axis] = 2 * hinges[i][axis];
        rows[n + i][3 * i + axis] += hinges[i + 1][axis];
        rows[n + i][3 * j + axis] += seam * hinges[i][axis];
        const a = (axis + 1) % 3, b = (axis + 2) % 3;
        const row = rows[2 * n + axis];
        row[3 * i + a] += hinges[i + 1][b];
        row[3 * i + b] -= hinges[i + 1][a];
        row[3 * j + a] -= seam * hinges[i][b];
        row[3 * j + b] += seam * hinges[i][a];
      }
    }
    return numericalRank(rows);
  }

  function flowDirections(model, curvatures = model.curvatures) {
    const first = model.vectorField('hierarchy', 1, curvatures);
    const second = model.vectorField('hierarchy', 2, curvatures);
    const secondSpeed = norm(second), firstSpeed = norm(first);
    const tolerance = 1e-8 * Math.max(1, firstSpeed, secondSpeed);
    const coefficient = firstSpeed > tolerance ? dot(first, second) / dot(first, first) : 0;
    const transverse = second.map((x, i) => x - coefficient * first[i]);
    const sine = firstSpeed > tolerance && secondSpeed > tolerance ? norm(transverse) / secondSpeed : null;
    return { sine, span: Number(firstSpeed > tolerance) + Number(norm(transverse) > tolerance) };
  }

  function liveConstraints(model, curvatures) {
    const configuration = curvatures === model.curvatures ? model.configuration
      : K.reconstruct(curvatures, model.torsionAngle, model.sign, model.initialFrame);
    const closure = K.closureData(configuration, model.sign);
    if (!closure.nearTarget || norm(closure.residual) > 3e-7) return null;
    // The N turning angles already quotient rotations. Only the six endpoint
    // constraints remain, so their nullity equals the full hinge Jacobian's
    // nullity minus the three rotations.
    const rows = K.angleClosureJacobian(configuration, closure, model.sign, false);
    const linearisedDimension = model.n - numericalRank(rows);
    return { linearisedDimension, rank: 3 * model.n - 3 - linearisedDimension };
  }

  function measure(model) {
    const rank = model.n <= denseRankLimit ? fixedTorsionRank(model) : null;
    const diagnostics = model.diagnostics();
    return { rank, linearisedDimension: rank === null ? null : 3 * model.n - 3 - rank, ...flowDirections(model),
      criticality: diagnostics.criticality, closure: Math.max(diagnostics.closure, diagnostics.monodromy),
      linking: diagnostics.linking };
  }

  function checkClosed(model) {
    const d = model.diagnostics();
    if (!(Math.max(d.closure, d.monodromy) < 2e-7)) {
      throw new Error('Closure accuracy was insufficient at this torsion. Choose a closer angle.');
    }
  }

  function makeSeed(n, torsion, side = 1) {
    const circle = F.criticalCircle(n, 3, 1);
    const model = new K.Model({ n, hinges: circle.hingesAt(0.3) });
    const gap = torsion - circle.torsionAngle;
    if (gap < -1e-10) throw new RangeError('The requested torsion is below the minimum.');
    if (gap < 1e-12) return model;
    const firstStep = Math.min(n === 8 ? k8Offset : 0.005, gap);
    // Opposite transverse seeds at the fold distinguish the two K7 components.
    // Their alternating turning sums have opposite signs and are conserved by X¹.
    model.curvatures = model.curvatures.map((x, i) => 2 * Math.tan(
      Math.atan(x / 2) + side * (i % 2 ? -1 : 1) * Math.sqrt(firstStep)));
    model.torsionAngle = circle.torsionAngle + firstStep;
    for (;;) {
      if (!model.project(40, 1e-12)) throw new Error('Continuation did not close the ring.');
      if (torsion - model.torsionAngle < 1e-12) break;
      model.torsionAngle = Math.min(torsion, model.torsionAngle + 0.02);
    }
    checkClosed(model);
    return model;
  }

  function advance(model, order, duration) {
    let remaining = duration;
    for (let i = 0; i < 60000 && Math.abs(remaining) > 1e-12; i++) {
      const dt = Math.sign(remaining) * Math.min(0.008, Math.abs(remaining));
      remaining -= model.advanceFlow('mkdv', order, dt);
    }
    if (Math.abs(remaining) > 1e-10) throw new Error('The flow did not reach the requested time.');
  }

  // Find a positively oriented return to the seed's transverse section, then
  // accept it only when every labelled curvature has returned.
  function measurePeriod(model) {
    const seed = model.snapshot();
    const velocity = model.vectorField('mkdv', 1);
    const axis = velocity.map(Math.abs).indexOf(Math.max(...velocity.map(Math.abs)));
    const orientation = Math.sign(velocity[axis]);
    const displacement = () => model.curvatures[axis] - seed.curvatures[axis];
    let previous = 0, time = 0;
    try {
      for (let i = 0; i < 24000; i++) {
        const step = model.advanceFlow('mkdv', 1, 0.01);
        time += step;
        const next = orientation * displacement();
        if (previous < 0 && next >= 0) {
          const afterCrossing = model.snapshot();
          let correction = step * next / (next - previous);
          advance(model, 1, -correction);
          for (let pass = 0; pass < 2; pass++) {
            const dt = displacement() / model.vectorField('mkdv', 1)[axis];
            advance(model, 1, -dt);
            correction += dt;
          }
          const error = norm(difference(model.curvatures, seed.curvatures));
          if (error < 2e-5) return { period: time - correction, error };
          model.restore(afterCrossing);
        }
        previous = next;
      }
      throw new Error('A numerical return of the labelled ring could not be resolved.');
    } finally { model.restore(seed); }
  }

  function checkReturn(model, times) {
    const seed = model.snapshot();
    try {
      advance(model, 1, times[0]);
      advance(model, 2, times[1]);
      return norm(difference(model.curvatures, seed.curvatures));
    } finally { model.restore(seed); }
  }

  function cellCoordinates(t1, t2) {
    const [a, b] = returns;
    const det = a[0] * b[1] - a[1] * b[0];
    return [(b[1] * t1 - b[0] * t2) / det, (a[0] * t2 - a[1] * t1) / det];
  }

  global.KaleidocycleFibreLab = Object.freeze({
    makeSeed, measure, flowDirections, liveConstraints, measurePeriod, advance, checkReturn, cellCoordinates, returns,
  });
})(typeof window === 'undefined' ? globalThis : window);
