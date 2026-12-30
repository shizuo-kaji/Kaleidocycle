/* Search a critical circle or orient a single closed pose for FDM.
 * Keep the ring's hinge lines and vary the printing normal and which link
 * carries each spindle or pair of cones. */
(function (root) {
  "use strict";
  const Fdm = root.KaleidocycleFdm;
  const Adaptive = root.KaleidocycleAdaptive;
  const Compact = root.KaleidocycleCompact;
  const Print = root.KaleidocyclePrint;
  const { Model } = root.Kaleidocycle;
  const samples = 24;

  function poses(circle) {
    const pose = (phase) => {
      const model = new Model({ n: circle.n, hinges: circle.binormals(phase) });
      return { points: model.displayVertices(), binormals: model.binormals };
    };
    // cn has its extrema a half-period apart. Its step along the linkage
    // is an integer multiple of 1/(2N) turns. Find the two extrema of
    // every joint using the signed bend, including the closing joint.
    const sweep = Array.from({ length: 2 * circle.n }, (_, i) => pose(i / (2 * circle.n)));
    const extremes = Array.from({ length: circle.n }, (_, i) => {
      const values = sweep.map(({ points: p, binormals: b }) => {
        const a = p[(i + circle.n - 1) % circle.n].map((v, j) => v - p[i][j]);
        const d = p[i + 1].map((v, j) => v - p[i][j]);
        const s = b[i].reduce((sum, x, j) => sum + x *
          (a[(j + 1) % 3] * d[(j + 2) % 3] - a[(j + 2) % 3] * d[(j + 1) % 3]), 0);
        return Math.atan2(s, -a.reduce((sum, x, j) => sum + x * d[j], 0));
      });
      return [values.indexOf(Math.min(...values)), values.indexOf(Math.max(...values))];
    });
    return { pose, extremes, sweep };
  }

  function checkPair(pair, matrices, limit) {
    const a = pair[0].transform(matrices[0]), b = pair[1].transform(matrices[1]);
    try { return a.minGap(b, limit + 0.02) >= limit - 0.002; }
    finally { a.delete(); b.delete(); }
  }

  async function attempt(builder, state, motion, tick) {
    const { n, cfg } = state;
    const cache = new Map(), checked = new Map();
    const sweeps = cfg.compact && cfg.design === "ring" ? [] : null;
    const count = motion ? samples : 1;
    const sweep = motion?.sweep.map(display => Adaptive.matrices(state, display));
    const next = i => (i + 1) % n, prev = i => (i + n - 1) % n;
    let result, fixedConflict = false;
    // A neighbouring pair depends only on three choices of hinge side.
    // Memoise the actual solids and local tests while resolving conflicts.
    function body(sides, i) {
      const key = i + ":" + sides[i] + sides[next(i)];
      if (cache.has(key)) return cache.get(key);
      let part;
      try {
        const design = cfg.compact ? Compact : Adaptive;
        part = design.link(builder, state, i, sides[i] === 1, sides[next(i)] === 0);
        if (!cfg.compact) Fdm.inspect(Print.meshArrays(part));
        cache.set(key, part);
        return part;
      } catch (error) {
        part?.delete();
        cache.set(key, null);
        return null;
      }
    }
    function conflict(sides) {
      for (let i = 0; i < n; ++i) {
        const j = prev(i);
        const key = i + ":" + sides[j] + sides[i] + sides[next(i)];
        if (!checked.has(key)) {
          const pair = [body(sides, j), body(sides, i)];
          checked.set(key, pair.every(Boolean) && (motion
            ? motion.extremes[i].every(t => {
              const matrices = [sweep[t][j], sweep[t][i]];
              if (!sweeps) return checkPair(pair, matrices, cfg.clearance);
              const check = Fdm.check(pair, { state, matrices }, cfg.clearance, [sweeps[j], sweeps[i]]);
              if (!check.ok && !check.adjustable.length) fixedConflict = true;
              return check.ok;
            })
            : pair[0].minGap(pair[1], cfg.clearance + 0.02) >= cfg.clearance - 0.002));
        }
        if (!checked.get(key)) return i;
      }
      return -1;
    }

    const pending = [Array(n).fill(0), Array(n).fill(1)], seen = new Set();
    try {
      if (sweeps) {
        for (let i = 0; i < n; i++) sweeps.push(Compact.ringSweep(builder, state, i));
      }
      while (pending.length && seen.size < 12) {
        const sides = pending.shift(), key = sides.join("");
        if (seen.has(key)) continue;
        seen.add(key);
        await tick(0);
        let failed = conflict(sides);
        if (fixedConflict) return null;
        let adjustable;
        if (failed === -1) {
          const parts = sides.map((_, i) => body(sides, i));
          const meshes = parts.map(s => Print.meshArrays(s));
          const plan = Adaptive.planFor(state, meshes);
          let gap = Infinity;
          for (let i = 0; i < count; ++i) {
            await tick(i);
            const matrices = i === 0 ? plan.matrices :
              Adaptive.matrices(state, motion.pose(plan.phase + i / samples));
            const check = Fdm.check(parts, { state, matrices }, cfg.clearance, sweeps);
            gap = Math.min(gap, check.gap);
            if (!check.ok) {
              if (check.adjustable?.length === 0) return null;
              adjustable = check.adjustable;
              failed = check.pair[1];
              break;
            }
          }
          if (failed === -1) {
            if (!cfg.compact) {
              try { parts.forEach(Fdm.checkLayers); }
              catch (error) { return null; }
            }
            const ringSupport = sweeps ? Compact.ringSupport(parts) : null;
            result = { cfg, parts, meshes, plan, gap, ringSupport, checked: true, checkedPoses: count };
            return result;
          }
        }
        const hinges = adjustable ? new Set(adjustable.flatMap(i => [i, next(i)]))
          : [failed, prev(failed), next(failed)];
        for (const i of hinges) {
          const alternative = sides.slice();
          alternative[i] ^= 1;
          pending.push(alternative);
        }
      }
      return null;
    } finally {
      sweeps?.forEach(s => s.delete());
      for (const part of cache.values()) if (part && !result?.parts.includes(part)) part.delete();
    }
  }

  function buildChoices(candidates, cfg) {
    if (cfg.compact) {
      const result = candidates.map(p => Compact.layout(p, cfg)).filter(Boolean);
      if (!result.length) {
        // Distinguish a spindle that needs more axial room from an
        // inclination for which neither kind of bearing can be printed.
        const longer = { ...cfg, ribbon_width: Compact.width.max };
        if (candidates.some(p => Compact.layout(p, longer))) {
          throw new Error("Hinges too short for these angles. Increase Hinge length or try a different pose.");
        }
        throw new Error("No suitable hinge angles. Try a different pose, Pins or Snap-in.");
      }
      return result.slice(0, 6);
    }
    const posesByTilt = candidates.filter(p => p.angles.every(a => a <= 33 || a >= 57));
    if (!posesByTilt.length) throw new Error("No suitable hinge inclinations. Try Ribbon, Pins or Snap-in.");
    const choices = posesByTilt.filter(p => Adaptive.engagement(p, cfg.clearance) > 0);
    if (!choices.length) throw new Error("The cones could slip out. Reduce the joint gap.");
    // Also try the lowest arrangement of the admissible inclinations.
    // A shorter foot can clear a neighbour even on a steeper overhang.
    const low = choices.slice().sort((a, b) => a.spread - b.spread).slice(0, 2);
    choices.splice(2, choices.length - 2, ...new Set([...low, ...choices.slice(2)]
      .filter(p => p !== choices[0] && p !== choices[1])));
    const layouts = choices.slice(0, 6).map(p => Adaptive.layout(p, cfg));
    // Try a higher socket arm before accepting a shallowly engaged pin.
    const weak = choices.findIndex(p => Adaptive.engagement(p, cfg.clearance) < 0.2);
    if (weak > 0 && weak < layouts.length) {
      layouts.splice(weak, 0, ...layouts.slice(0, 2).map(state => ({ ...state, raisedSocket: true })));
    }
    return layouts;
  }

  async function solve(builder, layouts, motion, progress) {
    const count = motion ? samples : 1;
    let fallback;
    try {
      for (const [i, state] of layouts.entries()) {
        const solution = await attempt(builder, state, motion, done => progress(i + 1, done, count));
        if (!solution) continue;
        if (!solution.ringSupport?.includes(2)) return solution;
        // Try the other orientations before showing a blocked ring.
        if (!fallback) fallback = solution;
        else solution.parts.forEach(p => p.delete());
      }
      if (fallback) {
        const solution = fallback;
        fallback = null;
        return solution;
      }
    } finally {
      fallback?.parts.forEach(p => p.delete());
    }
    const cfg = layouts[0].cfg;
    const choices = [];
    if (cfg.compact && (cfg.ribbon_width ?? Compact.width.default) > Compact.width.min) choices.push("a shorter hinge");
    if (cfg.edge_length < 60) choices.push("a longer edge");
    choices.push("another pose");
    throw new Error("No clear build found. Try " + choices.join(", ") + " or separate parts.");
  }

  async function plan(builder, circle, phase, cfg, progress) {
    const search = root.KaleidocycleFdmSearch;
    let candidates = search.candidates(circle, phase);
    // A multiply covered ring repeats the complete polygon. Flipping
    // individual joints cannot separate coincident links.
    const gcd = root.KaleidocycleFamilies.gcd;
    const copies = gcd(gcd(circle.n, circle.winding), circle.level);
    if (copies > 1) {
      const p = candidates[0].points, step = circle.n / copies;
      if (p.slice(step).every((v, i) => v.every((x, k) => Math.abs(x - p[i][k]) < 1e-7))) {
        throw new Error("This circle repeats the same links. Try separate parts.");
      }
    }
    // Retain low, previously sliced builds wherever possible. A steeper
    // build is an option for links with removable external supports.
    if (cfg.compact && !candidates.some(p => Compact.layout(p, cfg))) {
      candidates = search.candidates(circle, phase, true);
    }
    const layouts = buildChoices(candidates, cfg);
    return solve(builder, layouts, poses(circle), progress);
  }

  async function planPose(builder, model, cfg, progress) {
    const candidates = root.KaleidocycleFdmSearch.forPose(model,
      cfg.compact ? p => Compact.layout(p, cfg) : undefined);
    return solve(builder, buildChoices(candidates, cfg), null, progress);
  }

  // Preserve two actual connected hinges, preferably one of each kind.
  function trial({ meshes, plan, ringSupport }) {
    const { n, candidate } = plan.state;
    const all = Fdm.placements(plan);
    let best, score = -Infinity, priority = 0;
    // Symmetry can give several equal angle differences. Include the
    // greatest build height in the test, then prefer a more compact footprint.
    for (let i = 0; i < n; ++i) {
      const j = (i + 1) % n;
      const placements = [all[(i + n - 1) % n], all[i], all[j]];
      // Include a hard-to-support ring in the sample when possible.
      const risk = ringSupport ? Math.max(...placements.map(p => ringSupport[p.key])) : 0;
      const spread = Math.abs(candidate.angles[i] - candidate.angles[j]);
      if (risk < priority || (risk === priority && spread < score - 1e-6)) continue;
      const { lo, hi } = Print.bounds(placements.map(({ key, matrix }) => ({ ...meshes[key], matrix })));
      const size = hi.map((v, k) => v - lo[k]);
      if (best && risk === priority && Math.abs(spread - score) < 1e-6) {
        if (size[2] < best.size[2] - 1e-5) continue;
        if (Math.abs(size[2] - best.size[2]) < 1e-5 && Math.max(...size) >= Math.max(...best.size) - 1e-5) continue;
      }
      score = spread;
      priority = risk;
      best = { meshes, placements, size };
    }
    return best;
  }
  root.KaleidocycleFdmPlanner = Object.freeze({ plan, planPose, trial, samples });
})(typeof window === "undefined" ? globalThis : window);
