/* Flat print poses of the right-angle circle Γ(N/2, 1). */
(function (global) {
  "use strict";

  const { Model } = global.Kaleidocycle;
  const { affine } = global.KaleidocyclePrint;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const scaleBy = (a, s) => a.map((v) => v * s);
  const unit = (a) => scaleBy(a, 1 / Math.hypot(...a));
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
  ];

  function isCompatible(circle) {
    return Number.isInteger(circle?.n) && circle.n >= 6 && circle.n % 2 === 0 &&
      circle.winding === circle.n / 2 && circle.level === 1 && circle.rightAngle === true;
  }

  /**
   * Both parts start at a vertical hinge. A socket points forwards around
   * the ring and a fork backwards. Keep the choice of up on each labelled
   * hinge as it moves, even when B[N] and B[0] are opposite.
   */
  function placements(display, cfg, parity, up, scale = 1 / cfg.edge_length) {
    const { points, binormals } = display;
    const n = points.length - 1;
    return Array.from({ length: n }, (_, i) => {
      const socket = i % 2 === parity;
      const v = socket ? i : (i + 1) % n;
      const h = socket ? (i + 1) % n : i;
      const sign = ((v - parity) / 2) % 2 === 0 ? up : -up;
      const z = scaleBy(unit(binormals[v]), sign);
      const y = unit(cross(z, sub(points[h], points[v])));
      const x = cross(y, z);
      const origin = sub(scaleBy(points[v], cfg.edge_length), scaleBy(z, cfg.height));
      return affine([x, y, z].map((axis) => scaleBy(axis, scale)), scaleBy(origin, scale));
    });
  }

  // Only the convex hull of each part's XY projection can touch a bed edge.
  function hull(points) {
    points.sort(([x, y], [u, v]) => x - u || y - v);
    function chain(sorted) {
      const result = [];
      for (const p of sorted) {
        while (result.length >= 2) {
          const a = result.at(-2), b = result.at(-1);
          if ((b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0])) break;
          result.pop();
        }
        result.push(p);
      }
      return result.slice(0, -1);
    }
    return chain(points).concat(chain(points.reverse()));
  }

  function bounds(points, angle) {
    const c = Math.cos(angle), s = Math.sin(angle);
    let left = Infinity, right = -Infinity, bottom = Infinity, top = -Infinity;
    for (const [x, y] of points) {
      const u = c * x - s * y, v = s * x + c * y;
      left = Math.min(left, u);
      right = Math.max(right, u);
      bottom = Math.min(bottom, v);
      top = Math.max(top, v);
    }
    return { angle, width: right - left, depth: top - bottom,
      cx: (left + right) / 2, cy: (bottom + top) / 2 };
  }

  // Between two axis-aligned hull edges the supporting vertices are fixed.
  // Width and depth are then positive sinusoids, hence concave. The larger
  // is minimised at an endpoint or where the two are equal.
  function fitSquare(points) {
    const quarter = Math.PI / 2;
    const angles = points.map(([x, y], i) => {
      const [u, v] = points[(i + 1) % points.length];
      return (-Math.atan2(v - y, u - x) + 2 * Math.PI) % quarter;
    });
    angles.push(quarter);
    angles.sort((a, b) => a - b);
    let prev = bounds(points, 0), best = prev;
    const consider = (b) => {
      if (Math.max(b.width, b.depth) < Math.max(best.width, best.depth) - 1e-9) best = b;
    };
    for (const angle of angles) {
      const next = bounds(points, angle);
      const f = prev.width - prev.depth, g = next.width - next.depth;
      if (f * g < 0) {
        const delta = angle - prev.angle;
        const offset = Math.atan2(Math.sin(delta), Math.cos(delta) - g / f);
        consider(bounds(points, prev.angle + offset));
      }
      consider(next);
      prev = next;
    }
    return best;
  }

  /** Choose the nearest flat phase, then minimise the square bed side in mm. */
  function plan(circle, currentPhase, cfg, meshes) {
    if (!isCompatible(circle)) throw new Error("Choose a right-angle circle with closing index 1.");
    let lo = Infinity, hi = -Infinity;
    const outlines = [meshes.socket, meshes.fork].map(({ positions }) => {
      const points = [];
      for (let i = 0; i < positions.length; i += 3) {
        points.push([positions[i], positions[i + 1]]);
        lo = Math.min(lo, positions[i + 2]);
        hi = Math.max(hi, positions[i + 2]);
      }
      return hull(points);
    });
    const current = currentPhase - Math.floor(currentPhase);
    let best = null, nearest = Infinity, side = Infinity;
    for (const phase of [0, 0.25, 0.5, 0.75]) {
      const distance = Math.min(Math.abs(phase - current), 1 - Math.abs(phase - current));
      const parity = (phase * 4) % 2;
      const model = new Model({ n: circle.n, hinges: circle.binormals(phase) });
      const points = model.displayVertices(), binormals = model.binormals;
      const normal = unit(binormals[parity]);
      if (points.some((p) => Math.abs(dot(p, normal)) > 1e-8) ||
          binormals.some((b, i) => Math.abs(Math.abs(dot(b, normal)) -
            (i % 2 === parity ? 1 : 0)) > 1e-8)) continue;
      if (distance > nearest + 1e-10) continue;
      for (const up of [1, -1]) {
        // At zero yaw the first edge points along +X. Remove round-off in
        // the flat coordinates so all the link bases share the same Z.
        const x = unit(sub(points[1], points[0])), z = scaleBy(normal, up), y = cross(z, x);
        const flat = {
          points: points.map((p) => [dot(p, x), dot(p, y), 0]),
          binormals: binormals.map((b, i) => i % 2 === parity
            ? [0, 0, Math.sign(dot(b, z))] : [dot(b, x), dot(b, y), 0]),
        };
        const matrices = placements(flat, cfg, parity, up, 1);
        const footprint = matrices.flatMap((m, i) =>
          outlines[i % 2 === parity ? 0 : 1].map(([u, v]) =>
            [m[0] * u + m[4] * v + m[12], m[1] * u + m[5] * v + m[13]]));
        const fit = fitSquare(hull(footprint));
        const span = Math.max(fit.width, fit.depth);
        if (distance >= nearest - 1e-10 && span >= side - 1e-9) continue;
        nearest = distance;
        side = span;
        const c = Math.cos(fit.angle), s = Math.sin(fit.angle);
        for (const m of matrices) {
          for (const k of [0, 4, 12]) {
            const u = m[k], v = m[k + 1];
            m[k] = c * u - s * v;
            m[k + 1] = s * u + c * v;
          }
          m[12] -= fit.cx;
          m[13] -= fit.cy;
          m[14] = -lo;
        }
        best = { phase, parity, up, angle: fit.angle * 180 / Math.PI, matrices,
          size: [fit.width, fit.depth, hi - lo] };
      }
    }
    if (!best) throw new Error("No planar pose with alternating vertical and horizontal hinges.");
    return best;
  }

  global.KaleidocycleFdmPose = Object.freeze({ isCompatible, plan, placements,
    footprint: points => fitSquare(hull(points)) });
})(typeof window === "undefined" ? globalThis : window);
