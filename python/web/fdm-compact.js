/* A swept ribbon between two short, captive FDM bearings.
 * The outer surfaces can rest on removable build-plate supports. The
 * enclosed mating faces must grow from their own walls. All lengths in mm.
 */
(function initialiseCompact(root) {
  "use strict";

  const Print = root.KaleidocyclePrint;
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const mul = (a, t) => a.map(v => v * t);
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const unit = a => mul(a, 1 / Math.hypot(...a));
  const cross = (a, b) => a.map((_, i) =>
    a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3]);
  const rad = Math.PI / 180;
  // At 15 mm the outer cheeks still have 2.45 mm each at maximum clearance.
  const width = Object.freeze({ min: 15, max: 60, default: 20 });
  const defaultClearance = 0.35;
  const radius = 5;
  const start = 5.8, thickness = 2.7;
  const ringGap = 0.7;

  function bearing(angle, gap, half) {
    const common = { radius, half, gap };
    // Opposed cones on the shallower axes. Measure capture after taking
    // up all axial play. Keep both contact surfaces open to the outside.
    if (angle <= 35) {
      // Keep 3.9 mm for each outer cheek and gap on wider strips.
      // Moving the seats apart limits rocking, independent of the UI default.
      const socket = Math.max(4.5, half - 3.9);
      const tip = 3.78, inset = 0.08;
      const beta = Math.max(49, angle + 40.5) * rad;
      const depth = tip / Math.tan(beta);
      if (depth - inset - 2 * gap < 0.16) return null;
      return { ...common, steep: false, socket, tip, beta, depth, inset };
    }
    if (angle < 55) return null;
    // The spindle joins the strip at both ends. The two arms capture
    // the sleeve axially, so the pin can keep its full diameter throughout.
    const head = 3.06, flare = 1.68;
    const rise = flare / Math.tan(Math.min(30, angle - 40.5) * rad);
    const top = half - 1.95 - rise - gap - 0.16;
    const bottom = -half + 2.6 + gap;
    if (top - bottom < 4.5) return null;
    return { ...common, steep: true, top, bottom, head, rise, flare };
  }

  function layout(candidate, cfg) {
    const span = cfg.ribbon_width ?? width.default;
    if (!(span >= width.min && span <= width.max)) {
      throw new Error(`Use a hinge length of ${width.min}–${width.max} mm.`);
    }
    // Extend each side equally. The axes, mating radii and gap stay fixed.
    const half = span / 2;
    const hinges = candidate.angles.map(a => bearing(a, cfg.clearance, half));
    if (hinges.some(h => !h)) return null;
    const axes = candidate.binormals.slice(0, -1).map(a => mul(a, a[2] < 0 ? -1 : 1));
    // When a spindle is upright in a flat build the adjacent rounded
    // ribbon can start just above the first layer. Plane the whole base
    // together and retain a chamfer at the mouth of each moving sleeve.
    const trim = candidate.spread < 1e-7 && axes.some(a => a[2] > 1 - 1e-8) ? 0.3 : 0;
    return { candidate, axes, hinges, cfg, half, trim, n: axes.length,
      p: candidate.points.map(a => mul(a, cfg.edge_length)) };
  }

  // Sweep the strip and its openings together, using the signed model axes
  // even if a bearing had to be reversed for printing.
  function stripFrame({ p, cfg, candidate, half }, i) {
    const x = unit(sub(p[i + 1], p[i]));
    const u = candidate.binormals[i], v = cross(x, u), end = candidate.binormals[i + 1];
    const twist = Math.atan2(dot(v, end), dot(u, end));
    const length = cfg.edge_length - 2 * start;
    const taper = cfg.design === "ring" ? Math.min(1.35, half - 7.05) : 1.35;
    function section(t) {
      const angle = twist * (t - Math.sin(2 * Math.PI * t) / (4 * Math.PI));
      const c = Math.cos(angle), s = Math.sin(angle);
      const width = half - 0.1 - taper * Math.sin(Math.PI * t) ** 2;
      const origin = add(p[i], mul(x, start + t * length));
      const at = (q, y) => add(origin, add(mul(u, q * c - y * s), mul(v, q * s + y * c)));
      return { width, at };
    }
    return { length, twist, section };
  }

  // A lightly waisted rounded rectangle.
  function ribbon({ Mesh, Manifold }, { length, twist, section }) {
    const steps = Math.max(18, Math.ceil(Math.abs(twist) / (3 * rad)), Math.ceil(length / 0.9));
    const points = [], triangles = [];
    const round = 0.85, a = thickness / 2 - round;
    let count;
    for (let k = 0; k <= steps; k++) {
      const { width, at } = section(k / steps);
      const vertex = (q, y) => points.push(...at(q, y));
      for (let corner = 0; corner < 4; ++corner) {
        const right = corner === 0 || corner === 3 ? 1 : -1;
        const top = corner < 2 ? 1 : -1;
        for (let j = 0; j <= 3; j++) {
          const theta = (corner + j / 3) * Math.PI / 2;
          vertex(right * (width - round) + round * Math.cos(theta), top * a + round * Math.sin(theta));
        }
        if (corner % 2 === 0) {
          for (let j = 1; j < 10; j++) vertex(right * (width - round) * (1 - j / 5), top * (a + round));
        }
      }
      if (!k) count = points.length / 3;
      if (k) {
        const base = (k - 1) * count;
        for (let j = 0; j < count; j++) {
          const left = base + j, right = base + (j + 1) % count;
          triangles.push(left, right, right + count, left, right + count, left + count);
        }
      }
    }
    const back = count * steps;
    for (let j = 1; j < count - 1; j++) {
      triangles.push(0, j + 1, j, back, back + j, back + j + 1);
    }
    return new Manifold(new Mesh({ numProp: 3, vertProperties: new Float32Array(points),
      triVerts: new Uint32Array(triangles) }));
  }

  // A straight punch across a twisting link can break through a side rail.
  function windows(builder, { length, twist, section }, design, keep) {
    const diamond = design === "diamond";
    if (!diamond && design !== "frame") return [];
    const waist = 2 * section(0.5).width;
    const rail = Math.max(diamond ? 1.9 : 2.6, 0.09 * waist);
    const web = Math.max(1.65, 0.065 * waist);
    const opening = (waist - 2 * (rail + web)) / 3;
    // Keep at least 2.55 mm of solid strip beyond each bearing tab.
    const span = Math.min(length - 6.4, diamond ? Math.max(12, 5.5 * opening) : length);
    const steps = 2 * Math.ceil(Math.max(span, Math.abs(twist) / (2 * rad)));
    return Array.from({ length: diamond ? 3 : 1 }, (_, j) => {
      const centre = diamond ? (j - 1) * (opening + web) : 0;
      const points = [], triangles = [];
      for (let k = 0; k <= steps; k++) {
        const f = 2 * k / steps - 1, t = 0.5 + 0.5 * f * span / length;
        const { width, at } = section(t);
        // Blunt the diamond tips slightly, and ease the frame's corners.
        const inset = Math.max(0, 1.2 - 0.5 * span * (1 - Math.abs(f)));
        const extent = diamond ? 0.5 * opening * (1 - 0.90 * Math.abs(f))
          : width - rail - inset;
        for (let a = 0; a < 4; a++) {
          const q = centre + (a === 0 || a === 3 ? -extent : extent);
          const y = a < 2 ? -thickness : thickness;
          points.push(...at(q, y));
          if (k) {
            const i = 4 * (k - 1) + a, next = 4 * (k - 1) + (a + 1) % 4;
            triangles.push(i, next, next + 4, i, next + 4, i + 4);
          }
        }
      }
      const b = 4 * steps;
      triangles.push(0, 2, 1, 0, 3, 2, b, b + 1, b + 2, b, b + 2, b + 3);
      return keep(new builder.Manifold(new builder.Mesh({ numProp: 3,
        vertProperties: new Float32Array(points), triVerts: new Uint32Array(triangles) })));
    });
  }

  // An annular cut leaves two closed slots and a continuous middle rail
  // through the ring. Radial clearance is independent of the strip's twist.
  function ornament({ Manifold, CrossSection }, { p, candidate, half, cfg }, i, keep, cuts) {
    const axis = unit(sub(p[i + 1], p[i]));
    const u = candidate.binormals[i];
    const mid = mul(add(p[i], p[i + 1]), 0.5);
    const m = Print.affine([u, cross(axis, u), axis], mid);
    const revolve = profile => {
      const local = keep(Manifold.revolve(keep(new CrossSection([profile])), 64));
      return keep(local.transform(m));
    };
    // Limit the unsupported inner crown to a radius of 3.84 mm. Short
    // edges need extra room between rings sliding towards the same hinge.
    const outer = Math.min(6, 0.16 * cfg.edge_length, Math.max(4.7, 0.56 * half));
    const w = Math.min(1.2, Math.max(0.85, 0.18 * outer));
    const inner = outer - 2 * w, bevel = w * 0.52;
    const slot = Math.min(7.5, 0.25 * (cfg.edge_length - 2 * start));
    const ri = inner - ringGap, ro = outer + ringGap;
    if (cuts) cuts.push(revolve([[ri, -slot], [ro, -slot], [ro, slot], [ri, slot]]));
    // Extending just the straight portion sweeps the bevelled ring over
    // its entire axial travel, including simultaneous motion on two links.
    const end = cuts ? w : slot;
    return revolve([[inner + bevel, -end], [outer - bevel, -end],
      [outer, -end + bevel], [outer, end - bevel], [outer - bevel, end],
      [inner + bevel, end], [inner, end - bevel], [inner, -end + bevel]]);
  }

  // Collision geometry only. Keep it out of the preview and exported mesh.
  function ringSweep(builder, state, index) {
    const owned = [];
    let solid;
    try {
      solid = ornament(builder, state, index, s => { owned.push(s); return s; });
      return solid;
    } finally { for (const s of owned) if (s !== solid) s.delete(); }
  }

  // Estimate access from the build plate at the bottom of each loose ring.
  // A vertical ray is only a warning heuristic. A slicer can also bridge
  // sideways, so distinguish a tight approach from a fully blocked one.
  function ringSupport(parts) {
    const boxes = parts.map(p => p.boundingBox());
    return parts.map(part => {
      const shells = part.decompose();
      try {
        const loop = shells[0].volume() < shells[1].volume() ? shells[0] : shells[1];
        const bottom = loop.boundingBox().min[2];
        const open = (x, y) => !parts.some((s, i) => {
          const { min, max } = boxes[i];
          if (x < min[0] || x > max[0] || y < min[1] || y > max[1] || bottom <= min[2]) return false;
          return s.rayCast([x, y, bottom - 0.001], [x, y, min[2] - 1]).length > 0;
        });
        const { positions } = Print.meshArrays(loop);
        let risk = 2;
        for (let i = 0; i < positions.length; i += 3) {
          const height = positions[i + 2] - bottom;
          if (height > 0.4) continue;
          const x = positions[i], y = positions[i + 1];
          if (!open(x, y)) continue;
          risk = 1;
          if (height > 0.2) continue;
          // Check room for the reference profile's 0.55 mm XY gap.
          let clear = true;
          for (let j = 0; j < 8 && clear; ++j) {
            const a = j * Math.PI / 4;
            clear = open(x + 0.55 * Math.cos(a), y + 0.55 * Math.sin(a));
          }
          if (clear) return 0;
        }
        return risk;
      } finally { shells.forEach(s => s.delete()); }
    });
  }

  function link(builder, state, index, first, last) {
    const { Manifold, CrossSection } = builder;
    const { p, axes, hinges, n, trim, half } = state;
    const owned = [], pieces = [], cuts = [];
    function keep(s) { owned.push(s); return s; }
    const hull = points => keep(Manifold.hull(points));

    function end(i, other, male) {
      const o = p[i], axis = axes[i], x = unit(sub(p[other], o)), y = cross(axis, x);
      const m = Print.affine([x, y, axis], o);
      const at = (u, v, q) => Print.transformPoint(m, [u, v, q]);
      const section = (u, v, q) => [at(u, -v, q), at(u, v, q)];
      const { gap } = hinges[i];
      const revolve = profile => {
        const local = keep(Manifold.revolve(keep(new CrossSection([profile])), 48));
        return keep(local.transform(m));
      };
      function drum(lo, hi, bevelLo = 0.11, bevelHi = 0.11) {
        pieces.push(revolve([[0, lo], [radius - bevelLo, lo], [radius, lo + bevelLo],
          [radius, hi - bevelHi], [radius - bevelHi, hi], [0, hi]]));
      }
      // Tabs overlap the ribbon by 0.65 mm. Keep the full axial gap all
      // the way out to the rim so the neighbouring cheek can pass.
      function tab(lo, hi, inner = 4.0) {
        pieces.push(hull([lo, hi].flatMap(q => [
          ...section(inner, 1.56, q), ...section(start + 0.65, 1.24, q),
        ])));
      }
      if (!hinges[i].steep) {
        const { socket, beta, tip, inset } = hinges[i];
        const shoulder = socket + gap;
        if (male) {
          drum(-half, -shoulder, 0.55);
          drum(shoulder, half, 0.11, 0.55);
          tab(-half + 0.32, -shoulder);
          tab(shoulder, half - 0.32);
        } else {
          drum(-socket, socket);
          tab(-socket, socket);
        }
        const r = tip + (male ? 0 : gap / Math.cos(beta) + 0.035);
        const depth = r / Math.tan(beta);
        for (const sign of [-1, 1]) {
          const cone = keep(Manifold.cylinder(depth, 0, r, 48));
          const transform = Print.affine([x, mul(y, sign), mul(axis, sign)],
            at(0, 0, sign * (shoulder + inset - depth)));
          (male ? pieces : cuts).push(keep(cone.transform(transform)));
        }
      } else {
        const { head, bottom, top, rise, flare } = hinges[i];
        if (male) {
          const from = top + gap + 0.16, to = from + rise;
          const outer = head + flare;
          pieces.push(revolve([[0, -half], [head - 0.3 - trim, -half], [head, -half + 0.3 + trim],
            [head, from],
            [outer, to], [outer, half - 0.5], [outer - 0.5, half], [0, half]]));
          // A single radial arm leaves the underside of the sleeve open
          // to build-plate supports on either side of the short bridge.
          tab(-half, bottom - gap, 1.7);
          const inner = radius + gap + 0.1;
          tab(trim ? -half : -half + 0.6, half - 0.55, inner);
          // Both walls grow towards one another above the moving sleeve.
          pieces.push(hull([...section(inner, 1.26, from), ...section(start + 0.2, 1.26, from),
            ...section(inner - flare, 1.26, to), ...section(inner - flare, 1.26, half - 0.3),
            ...section(start + 0.2, 1.26, half - 0.3)]));
        } else {
          drum(bottom, top, 0.3, 0.2);
          tab(bottom, top);
          // Allow for the inscribed facets of the bore at every rotation.
          const bore = head + gap + 0.03;
          cuts.push(revolve([[0, bottom - 1], [bore + 0.25, bottom - 1],
            [bore + 0.25, bottom], [bore, bottom + 0.25],
            [bore, top + 1], [0, top + 1]]));
        }
      }
    }

    let solid;
    try {
      const frame = stripFrame(state, index);
      pieces.push(keep(ribbon(builder, frame)));
      cuts.push(...windows(builder, frame, state.cfg.design, keep));
      const loop = state.cfg.design === "ring" && ornament(builder, state, index, keep, cuts);
      end(index, (index + 1) % n, first);
      end((index + 1) % n, index, last);
      const body = keep(Manifold.union(pieces));
      const cut = cuts.length ? keep(Manifold.difference([body, ...cuts])) : body;
      const level = trim ? keep(cut.trimByPlane([0, 0, 1], p[0][2] - half + trim)) : cut;
      const clean = keep(keep(level.asOriginal()).simplify(0.0001));
      if (clean.status() !== "NoError" || clean.isEmpty() || clean.decompose().map(keep).length !== 1) {
        throw new Error("Disconnected ribbon at link " + (index + 1));
      }
      if (loop) {
        // Include the loose shell in inter-link checks, preview and export.
        // Check its own gap separately, before combining the two solids.
        if (!(clean.minGap(loop, ringGap + 0.01) >= ringGap - 0.002)) {
          throw new Error("Insufficient captive ring clearance at link " + (index + 1));
        }
        const pair = keep(clean.add(loop));
        if (pair.status() !== "NoError" || pair.decompose().map(keep).length !== 2) {
          throw new Error("The captive ring is not free at link " + (index + 1));
        }
        solid = pair;
      } else solid = clean;
      return solid;
    } finally {
      for (const s of owned) if (s !== solid) s.delete();
    }
  }
  root.KaleidocycleCompact = Object.freeze({ width, defaultClearance, ringGap, layout, link, ringSweep, ringSupport });
})(typeof window === "undefined" ? globalThis : window);
