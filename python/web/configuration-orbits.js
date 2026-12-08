/* Periodic coordinates on fixed-torsion fibres. All comparisons use labelled curvatures. */
(function (global) {
  'use strict';
  const K = global.Kaleidocycle, F = global.KaleidocycleFamilies, lab = global.KaleidocycleFibreLab;
  const wrap = (x) => x - Math.floor(x);
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const difference = (a, b) => a.map((v, i) => v - b[i]);

  /** The labelled curvatures of a critical circle at a phase given in turns. */
  function circleCurvatures(circle, fraction) {
    const q = circle.family.curvatures(wrap(fraction) * circle.family.phasePeriod);
    return circle.mirror ? q.map((v, i) => i % 2 ? -v : v) : q;
  }

  /** The derivative of circleCurvatures with respect to the phase in turns. */
  function circleTangent(circle, fraction) {
    const { amplitude, modulus, phasePeriod, step } = circle.family;
    const phase = wrap(fraction) * phasePeriod;
    return Array.from({ length: circle.n }, (_, i) => {
      const { sn, dn } = F.jacobiFunctions(phase + i * step, modulus);
      const value = -amplitude * sn * dn * phasePeriod;
      return circle.mirror && i % 2 ? -value : value;
    });
  }

  function phaseOf(circle, model) {
    if (circle.n !== model.n || circle.sign !== model.sign ||
        Math.abs(circle.torsionAngle - model.torsionAngle) > 2e-8) return null;
    const { amplitude, modulus, phasePeriod, step } = circle.family;
    const q = model.curvatures;
    // Invert cn away from its extrema. The other labelled hinges resolve its two branches.
    let i = 0;
    for (let j = 1; j < q.length; ++j) if (Math.abs(q[j]) < Math.abs(q[i])) i = j;
    const value = (circle.mirror && i % 2 ? -q[i] : q[i]) / amplitude;
    let lo = 0, hi = phasePeriod / 2;
    for (let k = 0; k < 34; ++k) {
      const mid = (lo + hi) / 2;
      if (F.jacobiFunctions(mid, modulus).cn > value) lo = mid;
      else hi = mid;
    }
    const u = (lo + hi) / 2;
    let fraction = null, error = Infinity;
    for (const candidate of [u, -u]) {
      const t = wrap((candidate - i * step) / phasePeriod);
      const distance = Math.hypot(...difference(circleCurvatures(circle, t), q));
      if (distance < error) { error = distance; fraction = t; }
    }
    return error <= 4e-6 * Math.max(1, Math.hypot(...q)) ? fraction : null;
  }

  // Some catalogue models store only rounded hinges. Test the complete labelled
  // principal circle (including its mirror) before relying on linearised rank.
  function principalCircle(model) {
    if (model.n < 6 || model.n > 120 ||
        K.recurrenceDiagnostics(model.curvatures, model.torsionAngle, model.sign).residual > 1e-4) return null;
    for (const mirror of [false, true]) {
      const circle = F.criticalCircle(model.n, 3, 1, { mirror });
      if (phaseOf(circle, model) !== null) return circle;
    }
    return null;
  }

  function phaseCircle(circle) {
    const saddle = circle.inertia && Math.min(circle.inertia[0], circle.inertia[1]) > 0;
    return {
      kind: 'circle',
      dimension: saddle ? circle.n - 6 : 1,
      exactCircle: circle,
      title: saddle ? 'Critical orbit' : 'Phase circle',
      description: saddle ? 'Only the critical orbit is drawn.' : '',
      coordinates(model) {
        const fraction = phaseOf(circle, model);
        return fraction === null ? null : [fraction];
      },
      target(x) { return { curvatures: circleCurvatures(circle, x), phase: wrap(x) * circle.family.phasePeriod }; },
    };
  }

  function alternatingSum(model) {
    // The mirror of an odd anti-oriented ring has periodic curvatures.
    return K.curvatureAngles(model.curvatures).reduce((sum, angle, i) =>
      sum + (model.sign === -1 && i % 2 ? -angle : angle), 0);
  }

  function periodic(model, preset = null) {
    const two = model.n === 8;
    if (model.n !== 7 && !two) return null;
    const initial = preset ? { ...preset.seed } : model.snapshot();
    const otherComponent = !two && alternatingSum(model) < 0;
    if (otherComponent) initial.curvatures = initial.curvatures.map(v => -v);
    if (two) {
      const mu8 = F.criticalCircle(8, 3, 1).torsionAngle;
      if (model.sign !== -1 || Math.min(Math.abs(initial.torsionAngle - mu8),
          Math.abs(Math.PI - initial.torsionAngle - mu8)) > 0.04) return null;
    }
    const work = new K.Model({ n: model.n, hinges: model.hinges() });
    work.restore(initial);
    if (two) {
      const a = work.vectorField('hierarchy', 1), b = work.vectorField('hierarchy', 2);
      const areaSquared = dot(a, a) * dot(b, b) - dot(a, b) ** 2;
      if (!(areaSquared > 1e-9 * Math.max(1, dot(a, a) * dot(b, b)))) return null;
    }

    // Translate on the orbit from a known pose. Invert the translation by
    // least squares on the full curvature vector, then verify the endpoint.
    function integrate(times) {
      if (times[0]) lab.advance(work, 1, times[0]);
      if (two && times[1]) lab.advance(work, 2, times[1]);
    }
    function match(start, goal, guess, maxCorrection) {
      work.restore({ ...initial, curvatures: start });
      const times = guess.slice();
      integrate(times);
      for (let i = 0; i < 7; ++i) {
        const delta = difference(goal, work.curvatures);
        if (Math.hypot(...delta) < 2e-8) return times;
        const v = work.vectorField('hierarchy', 1);
        const vv = dot(v, v);
        if (vv < 1e-12) return null;
        let dt1 = dot(delta, v) / vv, dt2 = 0;
        if (two) {
          const w = work.vectorField('hierarchy', 2);
          const vw = dot(v, w) / vv;
          const transverse = w.map((x, j) => x - vw * v[j]);
          const norm2 = dot(transverse, transverse);
          if (norm2 < 1e-10 * dot(w, w) || norm2 < 1e-14) return null;
          dt2 = dot(delta, transverse) / norm2;
          dt1 -= vw * dt2;
        }
        if (Math.hypot(dt1, dt2) > maxCorrection) return null;
        integrate([dt1, dt2]);
        times[0] += dt1;
        times[1] += dt2;
      }
      return null;
    }

    let periods, determinant;
    const seed = initial.curvatures;
    try {
      if (two) {
        // These are starting guesses only. Re-shoot both periods on this very fibre.
        // The mirror dual reverses X(1) and keeps X(2), so on the obtuse side
        // the first time of each return changes sign.
        const guesses = initial.torsionAngle > Math.PI / 2
          ? lab.returns.map(([a, b]) => [-a, b]) : lab.returns;
        periods = preset ? guesses : guesses.map(t => match(seed, seed, t, 0.8));
        if (periods.some(t => !t)) return null;
        determinant = periods[0][0] * periods[1][1] - periods[0][1] * periods[1][0];
        if (Math.abs(determinant) < 1) return null;
      } else {
        const period = preset || lab.measurePeriod(work);
        if (period.error > 1e-6 || period.period > 30) return null;
        periods = [[period.period, 0]];
      }
    } catch { return null; }

    const toFraction = ([a, b]) => two
      ? [(periods[1][1] * a - periods[1][0] * b) / determinant,
         (periods[0][0] * b - periods[0][1] * a) / determinant]
      : [a / periods[0][0], 0];
    let location = preset ? toFraction(preset.times).map(wrap) : [0, 0];
    let last = otherComponent ? model.curvatures.map(v => -v) : model.curvatures;
    let landmarks;
    // Reopening the overlay or resetting the model can skip a long piece of
    // the orbit. Recover the original coordinates using full-pose landmarks.
    function relocate(q) {
      if (!landmarks) {
        landmarks = [];
        const columns = two ? 8 : 24, rows = two ? 8 : 1;
        work.restore(initial);
        for (let i = 0; i < columns; ++i) {
          const column = work.snapshot();
          for (let j = 0; j < rows; ++j) {
            landmarks.push({ q: work.curvatures.slice(), xy: [i / columns, j / rows] });
            if (j + 1 < rows) integrate(periods[1].map(t => t / rows));
          }
          work.restore(column);
          integrate(periods[0].map(t => t / columns));
        }
      }
      const nearest = landmarks.map(p => ({ p, distance: Math.hypot(...difference(q, p.q)) }))
        .sort((a, b) => a.distance - b.distance).slice(0, 4);
      for (const { p } of nearest) {
        const times = match(p.q, q, [0, 0], 1.2);
        if (times) return p.xy.map((x, j) => wrap(x + toFraction(times)[j]));
      }
      return null;
    }
    const chart = {
      kind: two ? 'torus' : 'circle',
      dimension: two ? 2 : 1,
      title: two ? 'Torus · period cell' : 'Two periodic components',
      description: two ? 'Opposite edges connect.' : '',
      axisLabels: two ? ['u', 'v'] : ['Phase'],
      coordinates(current) {
        const other = !two && alternatingSum(current) < 0;
        const q = other ? current.curvatures.map(v => -v) : current.curvatures;
        const times = q === last ? [0, 0] : match(last, q, [0, 0], 0.8);
        if (times) {
          const offset = toFraction(times);
          location = location.map((x, j) => wrap(x + offset[j]));
        } else {
          const recovered = relocate(q);
          if (!recovered) return null;
          location = recovered;
        }
        last = q;
        return two ? location.slice() : [location[0], Number(other)];
      },
      target(x, y = 0) {
        const a = wrap(x + 0.5) - 0.5, b = two ? wrap(y + 0.5) - 0.5 : 0;
        work.restore(initial);
        integrate([a * periods[0][0] + (two ? b * periods[1][0] : 0),
                   a * periods[0][1] + (two ? b * periods[1][1] : 0)]);
        last = work.curvatures.slice();
        location = [wrap(x), two ? wrap(y) : 0];
        return { curvatures: !two && y === 1 ? last.map(v => -v) : last.slice() };
      },
    };
    if (!two) chart.components = ['Component +', 'Component −'];
    return chart;
  }

  global.KaleidocycleConfigurationOrbits = Object.freeze({
    circleCurvatures, circleTangent, phaseOf, principalCircle, phaseCircle, periodic,
  });
})(typeof window === 'undefined' ? globalThis : window);
