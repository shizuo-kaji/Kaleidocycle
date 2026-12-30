/* A flat, already linked FDM assembly for right-angle kaleidocycles.
 * Both link frames run from the vertical swivel at (0,0) to the horizontal
 * hinge at x = edge_length. Dimensions in mm, bed at z = 0.
 */
(function initialiseFdm(root) {
  "use strict";
  const defaults = Object.freeze({ edge_length: 32, clearance: 0.4, height: 4.6 });

  function config(edge = defaults.edge_length, gap = defaults.clearance) {
    if (!(edge >= 29 && edge <= 60)) throw new Error("use an FDM edge length from 29 to 60 mm");
    if (!(gap >= 0.25 && gap <= 0.55)) throw new Error("use an FDM gap from 0.25 to 0.55 mm");
    return Object.freeze({ ...defaults, edge_length: edge, clearance: gap, fdm: true });
  }

  // With a 0.20 mm profile, every connected path region above the first
  // layer must overlap material already present on the layer below it.
  function checkLayers(solid) {
    const top = solid.boundingBox().max[2];
    let previous;
    try {
      for (let i = 0; (i + 0.5) * 0.2 < top; ++i) {
        const current = solid.slice((i + 0.5) * 0.2);
        const below = previous;
        previous = current;
        if (!below) continue;
        const islands = current.decompose();
        try {
          for (const island of islands) {
            const support = island.intersect(below);
            try {
              if (support.area() <= 1e-6) throw new Error("Unsupported island on layer " + (i + 1));
            } finally { support.delete(); }
          }
        } finally {
          islands.forEach(region => region.delete());
          below.delete();
        }
      }
    } finally { previous?.delete(); }
  }

  function build({ Manifold, CrossSection }, cfg) {
    const { edge_length: e, clearance: g, height: h } = cfg;
    const owned = [];
    function keep(solid) { owned.push(solid); return solid; }
    const hull = (points) => keep(Manifold.hull(points));
    const union = (solids) => keep(Manifold.union(solids));
    const cut = (body, ...holes) => keep(Manifold.difference([body, ...holes]));
    const revolve = (points) => keep(Manifold.revolve(keep(new CrossSection([points])), 96));
    const section = (x, half, z0, z1) =>
      [[x, -half, z0], [x, half, z0], [x, half, z1], [x, -half, z1]];
    const sleeve = 4.6;
    const tine = sleeve + g;
    // A cone pointing inwards along the horizontal axis. Both its lower
    // flank and the roof of its matching socket rise at 45 degrees.
    function cone(side, radius) {
      const solid = keep(Manifold.cylinder(radius, radius, 0, 64));
      const turned = keep(solid.rotate([90 * side, 0, 0]));
      return keep(turned.translate([e, side * (tine + 0.1), h]));
    }

    function knuckle(y0, y1, start) {
      const profile = [[start, 0], [e + 2.6, 0], [e + 4.2, 1.8],
        [e + 4.2, 2 * h - 1.8], [e + 2.6, 2 * h], [e - 3, 2 * h], [start, 6]];
      return hull([y0, y1].flatMap((y) => profile.map(([x, z]) => [x, y, z])));
    }

    // Recess both lips of the horizontal joint on the first two layers.
    // A little lateral spread should not weld the long, parallel bed edges.
    function bevel(side, y, direction) {
      return hull([e - 12.5, e + 5].flatMap((x) =>
        [[y - direction * 0.27, -0.01], [y + direction * 0.01, -0.01],
          [y + direction * 0.01, 0.34]].map(([d, z]) => [x, side * d, z])));
    }

    function finish(body) {
      // Merge CSG seams before reducing to the float32 triangles for STL.
      const solid = keep(keep(body.asOriginal()).simplify(0.0001));
      if (solid.status() !== "NoError" || solid.isEmpty() || solid.volume() < 1) {
        throw new Error("could not build a solid FDM link");
      }
      const shells = solid.decompose();
      try {
        if (shells.length !== 1) throw new Error("the FDM link has disconnected parts");
      } finally { shells.forEach((s) => s.delete()); }
      checkLayers(solid);
      return solid;
    }

    let result;
    try {
      // A flared spindle is trapped at both ends in an hourglass bore.
      // Both flanks are slightly steeper than 45°. Offset the sloping
      // surfaces along their normals and allow extra space at the first layer.
      const allowance = Math.hypot(1, 0.9) * g + 0.01;
      const collar = revolve([[2.204 + g, 2.36], [4.18 + allowance, 0],
        [6.3, 0], [6.3, 6], [4.18 + allowance, 6], [2.204 + g, 3.64]]);
      const spindle = revolve([[0, 0], [3.75, 0], [3.94, 0.22], [2.2, 2.15],
        [2.2, 3.85], [4.1, 6], [5.55, 7.8], [5.55, 10.1], [4.9, 10.8], [0, 10.8]]);

      const arm = hull([...section(5.1, 2.45, 0, 6), ...section(e - 12, sleeve, 0, 6)]);
      const barrel = knuckle(-sleeve, sleeve, e - 12.2);
      const coneRadius = 2.95;
      const seatRadius = coneRadius + Math.SQRT2 * g + 0.012;
      const socket = finish(cut(union([collar, arm, barrel]), cone(1, seatRadius), cone(-1, seatRadius),
        bevel(1, sleeve, 1), bevel(-1, sleeve, 1)));

      // The fork grows from its own footprint. A sloping arm joins the
      // spindle above the collar, with no roof spanning the moving joint.
      const foot = 6.3 + g + 0.1;
      const post = hull([...section(foot, 2.45, 0.32, 10.8),
        ...section(foot + 0.25, 2.45, 0, 10.8), ...section(foot + 2.7, 2.45, 0, 10.8),
        ...section(foot + 7, 3.3, 0, 6.3)]);
      const cap = hull([...section(foot - 3, 2.1, 9.95, 10.8), ...section(foot + 0.1, 2.1, 6.65, 10.8)]);
      const shoulder = hull([...section(foot + 1, 2.4, 0, 6.3),
        ...section(e - 14, 9.6, 0, 6.3), ...section(e - 11.5, 9.6, 0, 6.3)]);
      const fork = finish(cut(union([post, spindle, cap, shoulder,
        knuckle(tine, 9.6, e - 12), knuckle(-9.6, -tine, e - 12),
        cone(1, coneRadius), cone(-1, coneRadius)]), bevel(1, tine, -1), bevel(-1, tine, -1)));
      result = { socket, fork };
      return result;
    } finally {
      for (const item of owned) {
        if (item !== result?.socket && item !== result?.fork) item.delete();
      }
    }
  }

  // On these flat parts a bridge or a new floating island would have a
  // down-facing surface. Check the actual export triangles, excluding the bed.
  function inspect({ positions: p, indices }) {
    let base = 0, overhang = 0;
    for (let i = 0; i < indices.length; i += 3) {
      const a = 3 * indices[i], b = 3 * indices[i + 1], c = 3 * indices[i + 2];
      const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
      const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const nz = ux * vy - uy * vx;
      if (nz >= 0) continue;
      if (Math.max(p[a + 2], p[b + 2], p[c + 2]) < 1e-6) base -= nz / 2;
      else {
        const slope = Math.atan2(-nz, Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz));
        overhang = Math.max(overhang, slope * 180 / Math.PI);
      }
    }
    if (!(base > 0 && overhang <= 45.01)) throw new Error("Check bed contact and overhangs.");
    return { base, overhang };
  }

  const key = (i, parity) => i % 2 === parity ? "socket" : "fork";
  function placements(plan) {
    return plan.matrices.map((matrix, i) => ({ key: plan.state ? i : key(i, plan.parity), matrix }));
  }

  // Measure complete links without cutting away the shared hinges.
  function check(parts, plan, limit, sweeps) {
    const solids = [], owners = [];
    let gap = limit + 0.02, pair, adjustable;
    try {
      for (const [i, { key, matrix }] of placements(plan).entries()) {
        // The body includes its centred ring, so test its full sweep
        // first to identify ring-ring clashes before any tied contacts.
        if (sweeps) {
          solids.push(sweeps[i].transform(matrix));
          owners.push(i);
        }
        solids.push(parts[key].transform(matrix));
        owners.push(i);
      }
      const boxes = solids.map((s) => s.boundingBox());
      for (let i = 0; i < solids.length; ++i) {
        for (let j = i + 1; j < solids.length; ++j) {
          // The sweep touches its own stops and contains its printed ring.
          if (owners[i] === owners[j]) continue;
          const a = boxes[i], b = boxes[j];
          if (a.max.some((v, k) => v + gap < b.min[k] || b.max[k] + gap < a.min[k])) continue;
          const d = solids[i].minGap(solids[j], gap);
          if (!Number.isFinite(d)) throw new Error("the gap measurement failed");
          if (d < gap) {
            gap = d;
            pair = [owners[i], owners[j]];
            // Each sweep precedes its body. Flipping a hinge cannot
            // relocate the path of a ring on the other link.
            if (sweeps) adjustable = [i, j].filter(k => k % 2 === 1).map(k => owners[k]);
          }
        }
      }
      return { gap, pair, adjustable, ok: gap + 0.002 >= limit };
    } finally { solids.forEach((s) => s.delete()); }
  }

  root.KaleidocycleFdm = Object.freeze({ config, defaults, build, inspect, checkLayers, placements, key, check });
})(typeof window === "undefined" ? globalThis : window);
