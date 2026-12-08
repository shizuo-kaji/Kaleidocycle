/* The stationary recurrence on torsion-critical rings and the closing defect.
 * The formulae follow src/kaleidocycle/stationary.py and "Integrable
 * deformations of Kaleidocycles". No modules or network APIs; load after
 * sim.js.
 */
(function initialiseStationary(global) {
  "use strict";

  const Mathematics = global.Kaleidocycle;
  if (!Mathematics) throw new Error("Load sim.js before stationary.js.");

  const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
  const weight = (value) => 1 + (value * value) / 4;

  /**
   * The invariant J = D[n] D[n+1] − lambda kappa[n] kappa[n+1] / 4 of the
   * stationary recurrence, averaged over the ring. It does not depend on n
   * exactly when the recurrence holds.
   */
  function stationaryInvariant(curvatures, multiplier, sign) {
    const next = Mathematics.twistedShift(curvatures, 1, sign);
    return curvatures.reduce(
      (sum, value, index) =>
        sum + weight(value) * weight(next[index]) -
          0.25 * multiplier * value * next[index],
      0,
    ) / curvatures.length;
  }

  /**
   * The stationary Lax vector
   *   a[n](nu) = (lambda − 2 cos nu − kappa[n] kappa[n+1] / 2,
   *               cos nu kappa[n] − kappa[n+1],  sin nu kappa[n]).
   * On a solution of the recurrence it is transported by the frame recursion
   * at every angle nu, and |a[n](nu)|² = (lambda − 2 cos nu)² + 4 (J − 1).
   */
  function stationaryLaxVector(curvatures, multiplier, angle, sign) {
    const next = Mathematics.twistedShift(curvatures, 1, sign);
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    return curvatures.map((value, index) => [
      multiplier - 2 * cosine - 0.5 * value * next[index],
      cosine * value - next[index],
      sine * value,
    ]);
  }

  /**
   * The constants beta[1], …, beta[count] with X(j) = beta[j] X(1) on a
   * critical ring. Their generating function is
   *   sum beta[j] t^(j−1) = (1 − 2 lambda t + (lambda² + 4 (J − 1)) t²)^(−1/2),
   * so beta[j] = w^(j−1) P_(j−1)(lambda / w) with w² = lambda² + 4 (J − 1) and
   * the Legendre polynomials P.
   */
  function flowProportionality(multiplier, invariant, count) {
    const squared = multiplier * multiplier + 4 * (invariant - 1);
    const beta = [1];
    if (count > 1) beta.push(multiplier);
    for (let degree = 1; degree + 1 < count; degree += 1) {
      beta.push(
        ((2 * degree + 1) * multiplier * beta[degree] -
          degree * squared * beta[degree - 1]) / (degree + 1),
      );
    }
    return beta.slice(0, count);
  }

  function sineGordonPotential(curvatures) {
    const angles = Mathematics.curvatureAngles(curvatures);
    const potential = [
      0.5 * (angles.slice(1).reduce((sum, value) => sum + value, 0) - angles[0]),
    ];
    for (let index = 1; index < angles.length; index += 1) {
      potential.push(potential[index - 1] - angles[index]);
    }
    return potential;
  }

  /**
   * The constant with X(sG) = −(1 − cos mu) / chi · X(1) on an anti-oriented
   * critical ring, where a[n](0) = −2 chi (cos u[n], sin u[n], 0) for the
   * sine–Gordon potential u and chi² = (1 − lambda / 2)² + J − 1.
   */
  function sineGordonProportionality(curvatures, multiplier, torsionAngle) {
    const potential = sineGordonPotential(curvatures);
    const lax = stationaryLaxVector(curvatures, multiplier, 0, -1);
    const chi = -0.5 * lax.reduce(
      (sum, vector, index) =>
        sum + vector[0] * Math.cos(potential[index]) +
          vector[1] * Math.sin(potential[index]),
      0,
    ) / curvatures.length;
    return chi === 0 ? NaN : -(1 - Math.cos(torsionAngle)) / chi;
  }

  /**
   * Compare the fields X(1), …, X(count), and the sine–Gordon field on an
   * anti-oriented ring, with X(1). `ratio` is the component along X(1) and
   * `transverse` the relative size of the remainder; `predicted` is the
   * constant of the critical case and is meaningful when `residual` vanishes.
   */
  function flowConstants(curvatures, torsionAngle, sign, count = 6) {
    const recurrence = Mathematics.recurrenceDiagnostics(curvatures, torsionAngle, sign);
    const multiplier = recurrence.multiplier;
    const invariant = stationaryInvariant(curvatures, multiplier, sign);
    const orders = Math.max(1, Math.min(count, curvatures.length));
    const beta = flowProportionality(multiplier, invariant, orders);
    const first = Mathematics.hierarchyField(curvatures, 1, sign);
    const firstSquared = dot(first, first);
    const compare = (field) => {
      if (!(firstSquared > 0)) return { ratio: NaN, transverse: NaN };
      const ratio = dot(field, first) / firstSquared;
      const remainder = field.map((value, index) => value - ratio * first[index]);
      const size = Math.sqrt(dot(field, field));
      return {
        ratio,
        transverse: size > 0 ? Math.sqrt(dot(remainder, remainder)) / size : 0,
      };
    };
    const rows = beta.map((predicted, index) => ({
      order: index + 1,
      predicted,
      ...compare(Mathematics.hierarchyField(curvatures, index + 1, sign)),
    }));
    const sineGordon = sign === -1
      ? {
        predicted: sineGordonProportionality(curvatures, multiplier, torsionAngle),
        ...compare(Mathematics.sineGordonField(curvatures, torsionAngle, -1)),
      }
      : null;
    return {
      multiplier,
      invariant,
      residual: recurrence.residual,
      speed: Math.sqrt(firstSquared),
      rows,
      sineGordon,
    };
  }

  /**
   * The closing defect D(nu) = ‖F[N](nu) − H‖² / 2 = 3 − tr(F[N](nu) H) of
   * the chain with the given curvatures and torsion angle nu, where
   * H = diag(1, sigma, sigma). It equals 4 sin²(theta / 2) for the rotation
   * angle theta of the twisted holonomy F[N](nu) H, and depends on the
   * curvatures alone: the torsion angle of the ring is where it vanishes.
   */
  function closingDefect(curvatures, sign, angle) {
    const turning = Mathematics.twistedShift(
      Mathematics.curvatureAngles(curvatures), 1, sign);
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    let f = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    for (const phi of turning) {
      const c3 = Math.cos(phi);
      const s3 = Math.sin(phi);
      // F ← F R1(nu) R3(phi)
      const next = new Array(9);
      for (let row = 0; row < 9; row += 3) {
        const x = f[row];
        const y = f[row + 1];
        const z = f[row + 2];
        const u = c * y + s * z;
        next[row] = c3 * x + s3 * u;
        next[row + 1] = -s3 * x + c3 * u;
        next[row + 2] = -s * y + c * z;
      }
      f = next;
    }
    const target = [1, 0, 0, 0, sign, 0, 0, 0, sign];
    return 0.5 * f.reduce((sum, value, index) => sum + (value - target[index]) ** 2, 0);
  }

  /** The closing defect on a uniform grid of spectral angles in [0, pi]. */
  function closingDefectCurve(curvatures, sign, samples = 181) {
    const angles = Array.from(
      { length: samples },
      (_, index) => (Math.PI * index) / (samples - 1),
    );
    return {
      angles,
      values: angles.map((angle) => closingDefect(curvatures, sign, angle)),
    };
  }

  /**
   * Vector area A = (1/2) sum gamma[n] × gamma[n+1] of a closed polygon given
   * with its first vertex repeated at the end. For a closed ring
   * D(nu) = |A|² (nu − mu)⁴ + O((nu − mu)⁵).
   */
  function vectorArea(vertices) {
    const area = [0, 0, 0];
    for (let index = 0; index + 1 < vertices.length; index += 1) {
      const a = vertices[index];
      const b = vertices[index + 1];
      area[0] += 0.5 * (a[1] * b[2] - a[2] * b[1]);
      area[1] += 0.5 * (a[2] * b[0] - a[0] * b[2]);
      area[2] += 0.5 * (a[0] * b[1] - a[1] * b[0]);
    }
    return area;
  }

  global.KaleidocycleStationary = Object.freeze({
    closingDefect,
    closingDefectCurve,
    flowConstants,
    flowProportionality,
    sineGordonProportionality,
    stationaryInvariant,
    stationaryLaxVector,
    vectorArea,
  });
})(typeof window === "undefined" ? globalThis : window);
