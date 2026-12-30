/* Candidate build directions for links with inclined hinge axes. */
(function (global) {
  "use strict";

  const rad = Math.PI / 180;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
  ];
  const unit = (v) => {
    const length = Math.hypot(...v);
    return v.map((x) => x / length);
  };
  const elevation = (z) => Math.asin(Math.min(1, Math.abs(z))) / rad;

  function describe(model, phase) {
    const points = model.displayVertices(), binormals = model.binormals;
    const area = [0, 0, 0];
    for (let i = 0; i < model.n; i++) {
      const v = cross(points[i], points[i + 1]);
      for (let j = 0; j < 3; j++) area[j] += v[j];
    }
    const normal = Math.hypot(...area) > 1e-9 ? unit(area) : binormals[0];
    // Include the symmetry plane through B[0] at phase zero in the search.
    const b = Math.abs(dot(normal, binormals[0])) < 0.99999 ? binormals[0] : binormals[1];
    const y = unit(cross(normal, b)), x = cross(y, normal);
    return { phase, points, binormals, normal, x, y };
  }

  // Prefer builds within 15 degrees of the area normal. The worst axis is
  // the one closest to 45 degrees, halfway between horizontal and vertical.
  function measure(pose, a, b, limit) {
    const tilt = Math.hypot(a, b);
    const angle = Math.min(tilt, limit) * rad;
    const c = Math.cos(angle), s = tilt ? Math.sin(angle) / tilt : 0;
    const up = pose.normal.map((v, i) => c * v + s * (a * pose.x[i] + b * pose.y[i]));
    let lo = Infinity, hi = -Infinity, worst = 0;
    for (let i = 0; i < pose.points.length - 1; i++) {
      const height = dot(pose.points[i], up);
      lo = Math.min(lo, height);
      hi = Math.max(hi, height);
      const q = dot(pose.binormals[i], up) ** 2;
      worst = Math.max(worst, Math.min(q, 1 - q));
    }
    return { pose, a, b, up, spread: hi - lo, worst: elevation(Math.sqrt(worst)) };
  }

  const directions = Array.from({ length: 48 }, (_, i) =>
    [Math.cos(i * Math.PI / 24), Math.sin(i * Math.PI / 24)]);

  // Different joints benefit from different compromises between a low ring
  // and extra angular margin. Leave room for rounding at 30° and 33°.
  const low = (limit) => (p) => p.spread + 2 * Math.max(0, p.worst - limit);
  const scores = [low(29.95), low(32.95), low(28), (p) => p.worst + p.spread, (p) => p.spread];

  function search(pose, wide = false) {
    const limit = wide ? 90 : 15;
    const stride = wide ? 3 : 1;
    const area = measure(pose, 0, 0, limit);
    const seeds = scores.map(() => area);
    for (let tilt = stride; tilt <= limit; tilt += stride) {
      for (const [x, y] of directions) {
        const p = measure(pose, tilt * x, tilt * y, limit);
        for (let i = 0; i < scores.length; i++) {
          if (scores[i](p) < scores[i](seeds[i])) seeds[i] = p;
        }
      }
    }
    const choices = seeds.map((best, index) => {
      const score = scores[index];
      for (let step = wide ? 1.5 : 0.75; step > 0.002; step /= 2) {
        for (let move = 0; move < 3; move++) {
          const prev = best;
          for (let i = 0; i < directions.length; i += 4) {
            const [x, y] = directions[i];
            const p = measure(pose, prev.a + step * x, prev.b + step * y, limit);
            if (score(p) < score(best)) best = p;
          }
          if (best === prev) break;
        }
      }
      return best;
    });
    return [area, ...choices];
  }

  function orient({ pose, spread }, up) {
    const y = unit(cross(up, Math.abs(up[0]) < 0.99 ? [1, 0, 0] : [0, 1, 0]));
    const x = cross(y, up);
    const rotate = (v) => [dot(x, v), dot(y, v), dot(up, v)];
    const binormals = pose.binormals.map(rotate);
    return { phase: pose.phase, up, points: pose.points.map(rotate), binormals,
      angles: binormals.slice(0, -1).map((b) => elevation(b[2])), spread };
  }

  function candidates(circle, phaseNow = 0, wide = false) {
    const now = phaseNow - Math.floor(phaseNow);
    // Cyclic shifts, reversal and a half-period cover the other phases of
    // a cn circle. Also keep the actual labelled pose as a candidate.
    const span = global.KaleidocycleFamilies.gcd(circle.n, circle.winding) / (4 * circle.n);
    const phases = new Set([0, now]);
    for (let i = 1; i <= 20; i++) phases.add(i * span / 20);
    const pool = [...phases].map(t => {
      const model = new global.Kaleidocycle.Model({ n: circle.n, hinges: circle.binormals(t) });
      return search(describe(model, t), wide);
    });
    const chosen = [];
    function include(p) {
      if (!chosen.some((q) => Math.abs(p.pose.phase - q.pose.phase) < 1e-5 &&
          dot(p.up, q.up) > Math.cos(0.25 * rad))) chosen.push(p);
    }
    // Always retain the phase-zero area normal and the optima at phase zero.
    pool[0].forEach(include);
    if (now !== 0) pool[1].forEach(include);
    for (const score of scores) {
      const best = pool.flat().sort((a, b) => score(a) - score(b))[0];
      include(best);
    }
    const tier = (p) => p.worst <= 30 ? 0 : p.worst <= 33 ? 1 : 2;
    const rank = (a, b) => tier(a) - tier(b) ||
      a.spread - b.spread + (tier(a) === 2 ? 0.09 : 0.01) * (a.worst - b.worst);
    for (const p of pool.flat().sort(rank)) {
      if (chosen.length >= 16) break;
      include(p);
    }
    return chosen.sort(rank).flatMap((p) => [orient(p, p.up), orient(p, p.up.map((v) => -v))]);
  }

  // A general pose has no known phase parameter. Keep all its vertices
  // and signed axes and search only for a rigid rotation of the assembly.
  function forPose(model, accepts = () => true) {
    const { residual, nearTarget } = global.Kaleidocycle.closureData(model.configuration, model.sign);
    if (!nearTarget || !(Math.hypot(...residual) < 1e-6)) {
      throw new Error("The current pose is not closed. Restore a closed pose before printing.");
    }
    const pose = describe(model, null);
    const pool = search(pose, true);
    // A Fibonacci hemisphere catches low orientations between azimuths.
    // Densify only for a narrow feasible region.
    const count = pool.some(a => a.worst < 33 && accepts(orient(a, a.up))) ? 2048 : 32768;
    const golden = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < count; ++i) {
      const tilt = Math.acos((i + 0.5) / count) / rad;
      const candidate = measure(pose, tilt * Math.cos(i * golden), tilt * Math.sin(i * golden), 90);
      if (candidate.worst <= 35) pool.push(candidate);
    }
    const score = p => p.spread + 0.2 * Math.max(0, p.worst - 30);
    pool.sort((a, b) => score(a) - score(b));
    const chosen = [], rejected = [];
    for (const candidate of pool) {
      if (candidate.worst > 35 || chosen.some(p => Math.abs(dot(p.up, candidate.up)) > Math.cos(2 * rad))) continue;
      // A low build with too little room for a spindle must not crowd
      // valid, steeper builds out of the shortlist. Both signs have the
      // same hinge elevations. Keep a sample for failure diagnostics.
      const oriented = orient(candidate, candidate.up);
      if (!accepts(oriented)) {
        if (rejected.length < 16) rejected.push(oriented);
        continue;
      }
      chosen.push(oriented);
      if (chosen.length === 16) break;
    }
    return (chosen.length ? chosen : rejected).flatMap(p => [p,
      orient({ pose, spread: p.spread }, p.up.map(x => -x))]);
  }

  global.KaleidocycleFdmSearch = Object.freeze({ candidates, forPose });
})(typeof window === "undefined" ? globalThis : window);
