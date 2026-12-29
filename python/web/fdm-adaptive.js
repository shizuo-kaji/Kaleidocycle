/* Individual FDM knuckles and arms for a spatial build pose.
 * All links share the same build frame in mm, with the bed at z = 0.
 */
(function initialiseAdaptive(root) {
  "use strict";
  const Print = root.KaleidocyclePrint;
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const mul = (a, t) => a.map((v) => v * t);
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const unit = (a) => mul(a, 1 / Math.hypot(...a));
  const cross = (a, b) => a.map((_, i) =>
    a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3]);
  const up = [0, 0, 1], rad = Math.PI / 180;

  const tipRadius = 4.65, inset = 0.1;
  const coneAngle = alpha => Math.max(50 * rad, alpha + 45.2 * rad);

  // Depth remaining after axial travel to the opposite face of the fork.
  function engagement(candidate, clearance) {
    return Math.min(...candidate.angles.filter(a => a <= 33).map(a =>
      tipRadius / Math.tan(coneAngle(a * rad)) - inset - 2 * clearance));
  }

  function layout(candidate, cfg) {
    const n = candidate.points.length - 1;
    const axes = candidate.binormals.slice(0, n).map((a) => mul(a, a[2] < 0 ? -1 : 1));
    const p = candidate.points.map((a) => mul(a, cfg.edge_length));
    // Lift the whole chain together. A shallow hinge needs room below its
    // centre for both the radial and axial extents of the tilted fork.
    const dz = Math.max(...axes.map((a, i) =>
      (a[2] < 0.71 ? 6.05 * Math.sqrt(1 - a[2] * a[2]) + 9.4 * a[2] + 0.4 : 5) - p[i][2]));
    return { n, axes, p: p.map((a) => add(a, [0, 0, dz])), dz, cfg, candidate };
  }

  function link(builder, state, index, first, last) {
    const { Manifold, CrossSection } = builder;
    const { n, axes, p, cfg } = state;
    const g = cfg.clearance, e = cfg.edge_length;
    const owned = [], shapes = [], seats = [], joins = [];
    function keep(solid) { owned.push(solid); return solid; }
    const hull = (points) => keep(Manifold.hull(points));
    const revolve = (profile, m) => {
      const solid = keep(Manifold.revolve(keep(new CrossSection([profile])), 48));
      return keep(solid.transform(m));
    };

    function end(i, other, male) {
      const b = axes[i], o = p[i], alpha = Math.asin(Math.min(1, b[2]));
      const t = unit(sub(p[other], o));
      const steep = b[2] > 0.71;
      const h = steep ? t : unit(cross(up, b));
      const reach = steep ? 11.8 : e * 0.40 * Math.abs(dot(h, t));
      let zm = (o[2] + p[other][2]) * 0.5;
      if (!steep && male) zm += 5.5;

      // Local coordinates (v, w, q) use q along the hinge and v towards
      // the arm. Project along a tilted post to reach a given layer height.
      const x = mul(h, dot(h, t) < 0 ? -1 : 1);
      const y = cross(b, x);
      const at = (v, w, q) => add(o, add(mul(x, v), add(mul(y, w), mul(b, q))));
      const byZ = (a, d, z) => add(a, mul(d, (z - a[2]) / d[2]));
      const m = Print.affine([x, y, b], o);
      if (!steep) {
        // The two cones point inwards along an axis elevated by alpha.
        // Their half-angle must exceed alpha + 45° so the lower flank
        // and the matching socket roof both rise at least 45°.
        const L = 5.3, fork = L + g, outer = fork + 3.65, R = 5.65;
        const slope = coneAngle(alpha);
        const cr = tipRadius, offset = fork + inset;
        // Convert normal clearance to a radial offset at fixed q, with
        // a small allowance for the polygonal approximation of the cone.
        const r = cr + (male ? 0 : g / Math.cos(slope) + 0.035);
        const depth = r / Math.tan(slope);
        const vr = y[2] > 0 ? 1 : -1;

        // The fork tines and central socket stand on parallel posts
        // perpendicular to the axis. This preserves their gap down to the bed.
        const raised = !male && state.raisedSocket;
        const strip = (a, d) => {
          const points = [];
          for (const q of [a, d]) {
            const here = at(0, 0, q);
            const start = Math.min(reach - 3, -R + (here[2] - R * Math.cos(alpha)) * (raised ? 0.93 : 0.84));
            for (const v of [start, reach]) points.push(byZ(at(v, 0, q), y, 0));
            points.push(byZ(at(reach, 0, q), y, zm + 3),
              at(-R, vr * (-R), q), at(-R, vr * R, q), at(reach, vr * R, q));
          }
          shapes.push(hull(points));
        };
        if (male) {
          strip(fork, outer);
          strip(-outer, -fork);
        } else {
          strip(-L, L);
        }
        for (const s of [-1, 1]) {
          const tip = keep(Manifold.cylinder(depth, 0, r, 40));
          const transform = Print.affine([x, mul(y, s), mul(b, s)], at(0, 0, s * (offset - depth)));
          (male ? shapes : seats).push(keep(tip.transform(transform)));
        }
        const startZ = Math.max(1, zm - (male ? 8 : raised ? 3 : 9));
        for (const q of male ? [-(outer + fork) / 2, (outer + fork) / 2] : [0]) {
          const points = [];
          for (const a of [-1.52, 1.52]) {
            for (const v of [reach - 3, reach - 0.15]) points.push(byZ(at(v, 0, q + a), y, startZ));
          }
          joins.push(points);
        }
      } else {
        // On a steep axis the taper opens away from the vertical. Limit
        // its half-angle to just below alpha - 45° for the same flank rise.
        const slope = Math.min(31 * rad, alpha - 45.25 * rad);
        const k = Math.tan(slope), R = 6.05, r = 3.9, a = 2.15;
        const len = (r - a) / k, waist = Math.max(0, len + 3.5 - o[2] / b[2]);
        const low = -o[2] / b[2] - 12, high = waist + len + 0.5;
        const inner = R + g + 0.15;
        const section = (v, w, q) => [at(v, -w, q), at(v, w, q)];
        const start = male ? inner : 4.95;
        const top = male ? high + g + 0.22 : high;
        // These posts run parallel to the tilted spindle. Extend them
        // below the bed and trim the whole link to a common flat base.
        const arm = hull([low, top].flatMap((q) =>
          [...section(start, 2.5, q), ...section(reach, 2.5, q)]));
        shapes.push(arm);
        if (male) {
          const d = (inner - r + 1.35) / 2;
          const peak = top + d / k, roof = peak + 2.45;
          shapes.push(revolve([[0, low], [r, low], [r, waist - len], [a, waist], [r, waist + len],
            [r, top], [r + d, peak], [r + d, roof], [0, roof]], m));
          shapes.push(hull([...section(inner, 2.15, top - 0.3), ...section(inner + 2.8, 2.15, top - 0.3),
            ...section(inner, 2.15, top), ...section(inner - d, 2.15, peak),
            ...section(inner - d, 2.15, roof), ...section(inner + 2.8, 2.15, roof)]));
        } else {
          // Revolve the spindle's clearance envelope to form the bore.
          // Subtract it after joining the arms so the entire bore stays
          // clear as the spindle turns.
          const allowance = g / Math.cos(slope) + 0.035;
          shapes.push(revolve([[0, low], [R, low], [R, high], [0, high]], m));
          seats.push(revolve([[0, low - 1], [r + allowance, low - 1], [r + allowance, waist - len],
            [a + allowance, waist], [r + allowance, waist + len], [r + allowance, high + 1],
            [0, high + 1]], m));
        }
        const joint = [];
        const z0 = Math.min(zm - 9, ...[-2.1, 2.1].flatMap((w) =>
          [reach - 3, reach - 0.1].map((v) => at(v, w, top)[2] - 1)));
        for (const w of [-2.1, 2.1]) {
          for (const v of [reach - 3, reach - 0.1]) joint.push(byZ(at(v, w, 0), b, Math.max(0.8, z0)));
        }
        joins.push(joint);
      }
    }

    let result;
    try {
      end(index, (index + 1) % n, first);
      end((index + 1) % n, index, last);
      // Give each side of the arch at least as much rise as horizontal
      // run. The extra 1.5 mm covers the half-diagonal of the 2 mm crown.
      const centre = mul(add(p[index], p[(index + 1) % n]), 0.5);
      let z = 0;
      for (const block of joins) {
        for (const [x, y, h] of block) {
          z = Math.max(z, h + Math.hypot(x - centre[0], y - centre[1]) + 1.5);
        }
      }
      const top = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => [centre[0] + x, centre[1] + y, z]);
      for (const block of joins) {
        const pts = [...top, ...block];
        shapes.push(hull([...pts, ...pts.map((a) => add(a, [0, 0, 5.2]))]));
      }
      const body = keep(Manifold.union(shapes));
      const cut = seats.length ? keep(Manifold.difference([body, ...seats])) : body;
      const clipped = keep(cut.trimByPlane(up, 0));
      const solid = keep(keep(clipped.asOriginal()).simplify(0.0001));
      if (solid.status() !== "NoError" || solid.isEmpty() || solid.decompose().map(keep).length !== 1) {
        throw new Error("Disconnected link " + index);
      }
      result = solid;
      return result;
    } finally {
      for (const s of owned) if (s !== result) s.delete();
    }
  }

  // Use the original signed binormals to carry each built link rigidly
  // from the build phase to the displayed phase.
  function matrices(state, display, scale = 1) {
    const { axes, p, cfg, candidate } = state;
    const source = candidate.binormals, to = display.binormals;
    return axes.map((_, i) => {
      const x = unit(sub(p[i + 1], p[i])), z = source[i], y = cross(z, x);
      const a = unit(sub(display.points[i + 1], display.points[i])), c = to[i], b = cross(c, a);
      const rotate = (v) => add(mul(a, dot(v, x)), add(mul(b, dot(v, y)), mul(c, dot(v, z))));
      const origin = sub(mul(display.points[i], cfg.edge_length), rotate(p[i]));
      return Print.affine([[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((v) => mul(rotate(v), scale)),
        mul(origin, scale));
    });
  }

  function planFor(state, meshes) {
    const vertices = [];
    let height = 0, base = Infinity;
    for (const { positions } of Object.values(meshes)) {
      for (let i = 0; i < positions.length; i += 3) {
        vertices.push([positions[i], positions[i + 1]]);
        height = Math.max(height, positions[i + 2]);
        base = Math.min(base, positions[i + 2]);
      }
    }
    const fit = root.KaleidocycleFdmPose.footprint(vertices);
    const c = Math.cos(fit.angle), s = Math.sin(fit.angle);
    // The supported ribbon has no feet. Lower its lowest exposed surface
    // to the bed, keeping every link in the same rigid build frame.
    if (state.hinges) state.dz = -base;
    const matrix = Print.affine([[c, s, 0], [-s, c, 0], [0, 0, 1]], [-fit.cx, -fit.cy, -base]);
    return {
      phase: state.candidate.phase, angle: fit.angle / rad, state,
      matrices: state.axes.map(() => matrix), size: [fit.width, fit.depth, height - base],
    };
  }

  root.KaleidocycleAdaptive = { layout, link, matrices, planFor, engagement };
})(typeof window === "undefined" ? globalThis : window);
