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

  function poseAt(circle, phase) {
    const model = new global.Kaleidocycle.Model({ n: circle.n, hinges: circle.binormals(phase) });
    const points = model.displayVertices(), binormals = model.binormals;
    const area = [0, 0, 0];
    for (let i = 0; i < circle.n; i++) {
      const v = cross(points[i], points[i + 1]);
      for (let j = 0; j < 3; j++) area[j] += v[j];
    }
    const normal = Math.hypot(...area) > 1e-9 ? unit(area) : binormals[0];
    // Include the symmetry plane through B[0] at phase zero in the search.
    const b = Math.abs(dot(normal, binormals[0])) < 0.99999 ? binormals[0] : binormals[1];
    const y = unit(cross(normal, b)), x = cross(y, normal);
    return { phase, points, binormals, normal, x, y };
  }

  // Tilt the polygon's area normal by at most 15 degrees. The worst axis is
  // the one closest to 45 degrees, halfway between horizontal and vertical.
  function measure(pose, a, b) {
    const tilt = Math.hypot(a, b);
    const angle = Math.min(tilt, 15) * rad;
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

  function search(pose) {
    const area = measure(pose, 0, 0);
    const seeds = scores.map(() => area);
    for (let tilt = 1; tilt <= 15; tilt++) {
      for (const [x, y] of directions) {
        const p = measure(pose, tilt * x, tilt * y);
        for (let i = 0; i < scores.length; i++) {
          if (scores[i](p) < scores[i](seeds[i])) seeds[i] = p;
        }
      }
    }
    const choices = seeds.map((best, index) => {
      const score = scores[index];
      for (let step = 0.75; step > 0.002; step /= 2) {
        for (let move = 0; move < 3; move++) {
          const prev = best;
          for (let i = 0; i < directions.length; i += 4) {
            const [x, y] = directions[i];
            const p = measure(pose, prev.a + step * x, prev.b + step * y);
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

  function candidates(circle, phaseNow = 0) {
    const now = phaseNow - Math.floor(phaseNow);
    // Cyclic shifts, reversal and a half-period cover the other phases of
    // a cn circle. Also keep the actual labelled pose as a candidate.
    const span = global.KaleidocycleFamilies.gcd(circle.n, circle.winding) / (4 * circle.n);
    const phases = new Set([0, now]);
    for (let i = 1; i <= 20; i++) phases.add(i * span / 20);
    const pool = [...phases].map((t) => search(poseAt(circle, t)));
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

  global.KaleidocycleFdmSearch = Object.freeze({ candidates });
})(typeof window === "undefined" ? globalThis : window);
