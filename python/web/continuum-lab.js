/* Continuum limits of closed cn branches. The finite curves use families.js.
 * The comparison curve solves the independent smooth frame equation at the
 * root of the limiting closing integral (Theorem E and its branch extension).
 */
(function initialiseContinuumLab(global) {
  "use strict";

  const families = global.KaleidocycleFamilies;
  const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const limits = new Map();

  // The AGM expansion gives 1 − E/K = k²/2 + c₁² + 2c₂² + … .
  function ellipticParts(k) {
    let a = 1, b = Math.sqrt(1 - k * k);
    let deficit = k * k / 2, weight = 1;
    while (a - b > 2e-16) {
      const c = (a - b) / 2;
      deficit += weight * c * c;
      [a, b] = [(a + b) / 2, Math.sqrt(a * b)];
      weight *= 2;
    }
    return { quarter: Math.PI / (2 * a), deficit, t: Math.sqrt(Math.max(0, 1 - 2 * deficit)) };
  }

  function closingDensity(k) {
    if (k === 0) return 3 * Math.PI;
    const { quarter, deficit, t } = ellipticParts(k);
    return 6 * quarter * t * Math.hypot(deficit, k * t) / (k * (1 - k * k));
  }

  function closingIntegral(k) {
    function integrate(lo, hi, fl, fm, fr, coarse, tolerance, depth) {
      const mid = (lo + hi) / 2;
      const ml = closingDensity((lo + mid) / 2), mr = closingDensity((mid + hi) / 2);
      const left = (mid - lo) * (fl + 4 * ml + fm) / 6;
      const right = (hi - mid) * (fm + 4 * mr + fr) / 6;
      const difference = left + right - coarse;
      if (Math.abs(difference) <= 15 * tolerance || depth === 0) {
        return left + right + difference / 15;
      }
      return integrate(lo, mid, fl, ml, fm, left, tolerance / 2, depth - 1)
        + integrate(mid, hi, fm, mr, fr, right, tolerance / 2, depth - 1);
    }
    const fl = closingDensity(0), fm = closingDensity(k / 2), fr = closingDensity(k);
    return integrate(0, k, fl, fm, fr, k * (fl + 4 * fm + fr) / 6, 2e-12, 20);
  }

  function branchLimit(m, j) {
    if (!Number.isInteger(m) || !Number.isInteger(j) || m < 3 || j < 1 || 2 * j >= m) {
      throw new RangeError("Choose an integer winding m ≥ 3 and a closing index 1 ≤ j < m/2.");
    }
    const key = m + "/" + j;
    if (limits.has(key)) return limits.get(key);
    // Above the planar endpoint the density extends by zero. Its integral
    // there is 3π, strictly above 6πj/m for every admitted branch.
    let lo = 0, hi = 0.99;
    const target = 6 * Math.PI * j / m;
    for (let step = 0; step < 48; step += 1) {
      const mid = (lo + hi) / 2;
      if (closingIntegral(mid) < target) lo = mid;
      else hi = mid;
    }
    const k = (lo + hi) / 2, { quarter, deficit, t } = ellipticParts(k);
    const C = 2 * m * quarter * t;
    // RIMS eq. (total-torsion-second-term): Nμ = C + A/N² + O(N⁻⁴).
    const A = 2 * m ** 2 * quarter ** 2 * C * (k * k - deficit) / 3;
    const result = { m, j, k, quarter, C, A };
    limits.set(key, result);
    return result;
  }

  function compareSize(n, limit) {
    if (!Number.isSafeInteger(n) || n <= 2 * limit.m) {
      throw new RangeError("This fixed-branch comparison requires N > 2m.");
    }
    const circle = families.criticalCircle(n, limit.m, limit.j);
    const total = n * circle.torsionAngle;
    return { n, circle, k: circle.family.modulus, total, scaledGap: n * n * (total - limit.C) };
  }

  // Rows of [T, normal, binormal, position] evolve by the frame equation.
  function frameDerivative(state, curvature, torsion) {
    const result = new Array(12);
    for (let i = 0; i < 12; i += 4) {
      result[i] = curvature * state[i + 1];
      result[i + 1] = torsion * state[i + 2] - curvature * state[i];
      result[i + 2] = -torsion * state[i + 1];
      result[i + 3] = state[i];
    }
    return result;
  }

  function curveComparison(row, limit, z0) {
    const { n, circle } = row;
    const phase = 2 * circle.family.quarterPeriod * z0;
    const kappa = circle.family.curvatures(phase);
    const { vertices } = global.Kaleidocycle.reconstruct(kappa, circle.torsionAngle, circle.sign, identity);
    const polygon = vertices.map(point => point.map(v => v / n));
    const scaled = kappa.map(v => n * v);
    const amplitude = 4 * limit.m * limit.k * limit.quarter;
    const profile = x => amplitude * families.jacobiFunctions(
      2 * limit.quarter * (z0 + limit.m * x), limit.k,
    ).cn;
    const smooth = [[0, 0, 0]], smoothCurvature = [profile(0)];
    // A multiple of N makes the ODE nodes coincide with every polygon vertex.
    const subdivisions = Math.ceil(Math.max(480, 144 * limit.m) / n);
    const count = n * subdivisions, h = 1 / count;
    let state = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
    let positionError = 0, curvatureError = 0;
    const trial = (slope, step) => state.map((v, i) => v + step * slope[i]);
    for (let i = 0; i < count; i += 1) {
      const first = smoothCurvature[i], middle = profile((i + 0.5) * h), last = profile((i + 1) * h);
      const a = frameDerivative(state, first, limit.C);
      const b = frameDerivative(trial(a, h / 2), middle, limit.C);
      const c = frameDerivative(trial(b, h / 2), middle, limit.C);
      const d = frameDerivative(trial(c, h), last, limit.C);
      state = state.map((v, q) => v + h * (a[q] + 2 * b[q] + 2 * c[q] + d[q]) / 6);
      smooth.push([state[3], state[7], state[11]]);
      smoothCurvature.push(last);
      if ((i + 1) % subdivisions === 0) {
        const site = (i + 1) / subdivisions;
        const point = smooth[i + 1];
        positionError = Math.max(positionError, Math.hypot(...point.map((v, q) => v - polygon[site][q])));
      }
    }
    for (let site = 0; site < n; site += 1) {
      curvatureError = Math.max(curvatureError, Math.abs(scaled[site] - smoothCurvature[site * subdivisions]));
    }
    // The RIMS axis alignment has O(N⁻²) position error, so fitting the
    // vertices by a least-squares rigid motion also gives O(N⁻²) RMS error.
    const sites = polygon.slice(0, n);
    const references = sites.map((_, i) => smooth[i * subdivisions]);
    const centre = points => [0, 1, 2].map(q => points.reduce((sum, p) => sum + p[q], 0) / n);
    const centred = (p, mean) => p.map((v, q) => v - mean[q]);
    const pc = centre(sites), rc = centre(references);
    const rotation = global.Kaleidocycle.bestRotation(
      sites.map(p => centred(p, pc)), references.map(p => centred(p, rc)),
    );
    const aligned = polygon.map(p => {
      const local = centred(p, pc);
      return rc.map((v, q) => v + local.reduce((sum, x, j) => sum + rotation[3 * q + j] * x, 0));
    });
    const squaredError = references.reduce((sum, p, i) =>
      sum + aligned[i].reduce((s, v, q) => s + (v - p[q]) ** 2, 0), 0);
    return {
      polygon, aligned, smooth, scaled, smoothCurvature, positionError, curvatureError,
      alignedRms: Math.sqrt(squaredError / n),
    };
  }

  const colours = { limit: "#c9f28c", finite: "#75bff2", axis: "#98a59b", grid: "#35423a" };
  function plot(canvas, data, mode, fitShape) {
    const width = 540, height = 344;
    canvas.width = width * 2;
    canvas.height = height * 2;
    const ctx = canvas.getContext("2d");
    ctx.scale(2, 2);
    const curvature = mode === "curvature";
    let smooth, finite;
    if (curvature) {
      smooth = data.smoothCurvature.map((v, i, all) => [i / (all.length - 1), v]);
      finite = data.scaled.map((v, i, all) => [i / all.length, v]);
    } else {
      const axes = { xy: [0, 1], xz: [0, 2], yz: [1, 2] }[mode];
      const project = p => [p[axes[0]], p[axes[1]]];
      smooth = data.smooth.map(project);
      finite = (fitShape ? data.aligned : data.polygon).map(project);
    }
    const pad = 35, all = smooth.concat(finite);
    const bounds = [0, 1].map(axis => {
      const values = all.map(p => p[axis]);
      return [Math.min(...values), Math.max(...values)];
    });
    const span = bounds.map(([min, max]) => Math.max(1e-12, max - min));
    const mid = bounds.map(([min, max]) => (min + max) / 2);
    const factorX = (width - 2 * pad) / span[0], factorY = (height - 2 * pad) / span[1];
    const equal = Math.min(factorX, factorY);
    const px = ([x]) => width / 2 + (x - mid[0]) * (curvature ? factorX : equal);
    const py = ([, y]) => height / 2 - (y - mid[1]) * (curvature ? factorY : equal);
    function stroke(points, colour, weight) {
      ctx.beginPath();
      points.forEach((p, i) => i ? ctx.lineTo(px(p), py(p)) : ctx.moveTo(px(p), py(p)));
      ctx.strokeStyle = colour;
      ctx.lineWidth = weight;
      ctx.stroke();
    }
    if (curvature) {
      stroke([[0, 0], [1, 0]], colours.grid, 1.5);
      ctx.font = "17px system-ui";
      ctx.fillStyle = colours.axis;
      ctx.fillText("0", pad - 5, height - 7);
      ctx.fillText("s = 1", width - pad - 31, height - 7);
      ctx.fillText("Nκ", 5, 22);
      ctx.fillText(span[1] > 20 ? bounds[1][1].toFixed(0) : bounds[1][1].toFixed(1), pad + 3, 22);
    }
    stroke(smooth, colours.limit, 3);
    if (!curvature) stroke(finite, colours.finite, 1.4);
    ctx.fillStyle = colours.finite;
    finite.forEach(p => {
      ctx.beginPath();
      ctx.arc(px(p), py(p), curvature ? 3.5 : 2.3, 0, 2 * Math.PI);
      ctx.fill();
    });
  }

  function create({ container, getSelection }) {
    container.innerHTML = `
      <p data-output="selection" class="hint"></p>
      <button type="button" class="primary-button" data-control="compare">Compare current branch</button>
      <details class="analysis-detail">
        <summary>Choose another branch</summary>
        <div class="field-grid">
          <label>Winding m<select data-control="winding"></select></label>
          <label>Closing index j<select data-control="branch"></select></label>
        </div>
        <label class="control">Starting hinge count N<input type="number" max="120" step="1" data-control="start" value="9"></label>
        <button type="button" class="ghost-button" data-control="manual">Compare this branch</button>
      </details>
      <p class="hint" data-output="status" role="status"></p>
      <div data-output="results" hidden>
        <dl class="analysis-values">
          <div><dt>Limit modulus k</dt><dd data-output="modulus"></dd></div>
          <div><dt>Limit torsion C</dt><dd data-output="torsion"></dd></div>
          <div><dt>Correction A</dt><dd data-output="correction"></dd></div>
        </dl>
        <div style="overflow-x:auto"><table aria-label="Branch convergence by hinge count" style="width:100%;font-variant-numeric:tabular-nums;text-align:right">
          <thead><tr><th scope="col">N</th><th scope="col">k</th><th scope="col">Nμ</th><th scope="col">N²(Nμ − C)</th></tr></thead>
          <tbody></tbody>
        </table></div>
        <div class="field-grid control">
          <label>Hinges N<select data-control="size"></select></label>
          <label>Comparison<select data-control="view">
            <option value="curvature">Signed curvature</option>
            <option value="xy">Centre line · xy</option><option value="xz">Centre line · xz</option>
            <option value="yz">Centre line · yz</option>
          </select></label>
        </div>
        <label data-output="alignment" class="switch-row control" hidden><span>Rigidly align vertices</span><input type="checkbox" data-control="fit"></label>
        <label class="control">Normalised phase z₀ <output data-output="phase">0.00</output>
          <input type="range" data-control="phase" min="0" max="2" step="any" value="0"></label>
        <canvas role="img" aria-label="Discrete and smooth limit comparison" style="display:block;width:100%;aspect-ratio:540/344"></canvas>
        <p class="hint"><span style="color:#75bff2">● Discrete</span> · <span style="color:#c9f28c">━ Smooth limit</span></p>
        <dl class="analysis-values"><div><dt data-output="errorLabel"></dt><dd data-output="error"></dd></div></dl>
      </div>
      <details class="theory-note">
        <summary>Continuum scaling</summary>
        <p>At fixed winding m and closing index j, Nμ decreases to C on the acute branch N &gt; 2m. The expansion is Nμ = C + A/N² + O(N⁻⁴).</p>
        <p>With edge length 1/N, the scaled curvature converges with error O(N⁻²).
        The centre lines start at the origin with matching frames, giving position error O(N⁻¹).
        A rigid alignment improves the RMS vertex error to O(N⁻²).</p>
      </details>`;
    const control = name => container.querySelector('[data-control="' + name + '"]');
    const output = name => container.querySelector('[data-output="' + name + '"]');
    const size = control("size"), winding = control("winding"), branch = control("branch"), start = control("start");
    const table = container.querySelector("tbody"), canvas = container.querySelector("canvas");
    let rows = [], limit, curve, frame = 0, revision = 0, activeSource = "";
    let modelRef, selectionKey;
    const keyOf = s => s ? [s.n, s.m, s.j].join("/") : "";
    // The branch is the acute (or right-angle) circle Γ_{m,j}, m ≤ N/2. The
    // mirror circle Γ_{N−m,j} at phase t is the mirror image of it at −t.
    const acute = s => ({ ...s, m: Math.min(s.m, s.n - s.m),
      phaseFraction: 2 * s.m > s.n ? -s.phaseFraction : s.phaseFraction });

    function resetResults() {
      revision++;
      cancelAnimationFrame(frame);
      rows = []; curve = null; activeSource = "";
      output("results").hidden = true;
      output("status").textContent = "";
      control("compare").disabled = false;
      control("manual").disabled = false;
    }
    function setBranches(j) {
      const m = Number(winding.value);
      branch.replaceChildren();
      for (let i = 1; 2 * i < m; ++i) branch.add(new Option(String(i), String(i)));
      branch.value = String(Math.min(j, branch.length));
      start.min = String(2 * m + 1);
    }
    for (let m = 3; m <= 30; ++m) winding.add(new Option(String(m), String(m)));
    setBranches(1);

    function refresh(model = modelRef) {
      const selection = getSelection(), key = keyOf(selection);
      if (selectionKey === key && modelRef === model) return;
      selectionKey = key; modelRef = model;
      resetResults();
      const label = output("selection");
      control("compare").hidden = !selection;
      if (!selection) {
        label.textContent = "This model has no identified elliptic branch.";
        return;
      }
      const { n, m, j } = acute(selection);
      label.textContent = "Current branch · N = " + n + " · m = " + m + " · j = " + j
        + (m !== selection.m ? " · acute representative of m = " + selection.m + " (μ = π − μ*)" : "")
        + (n === 2 * m ? ". Refinement starts at N = " + (n + 1) + "." : "");
      if (m <= 30) {
        winding.value = String(m); setBranches(j);
        start.value = String(Math.max(Number(start.min), Math.min(n, 120)));
      }
    }
    winding.addEventListener("change", () => {
      setBranches(Number(branch.value)); start.value = String(Math.max(Number(start.min), Number(start.value)));
      if (activeSource === "manual") resetResults();
    });
    for (const field of [branch, start]) field.addEventListener("input", () => {
      if (activeSource === "manual") resetResults();
    });
    function draw() {
      if (!curve) return;
      const mode = control("view").value, fit = control("fit").checked;
      output("alignment").hidden = mode === "curvature";
      plot(canvas, curve, mode, fit);
      output("errorLabel").textContent = mode === "curvature" ? "Max curvature error"
        : fit ? "RMS vertex error · aligned" : "Max vertex error · matched frames";
      const error = mode === "curvature" ? curve.curvatureError : fit ? curve.alignedRms : curve.positionError;
      output("error").textContent = error.toExponential(3);
    }
    function refreshCurve() {
      const row = rows[size.selectedIndex];
      if (!row) return;
      const phase = Number(control("phase").value);
      output("phase").textContent = phase.toFixed(4);
      curve = curveComparison(row, limit, phase);
      draw();
    }
    control("phase").addEventListener("input", () => {
      cancelAnimationFrame(frame); frame = requestAnimationFrame(refreshCurve);
    });
    size.addEventListener("change", refreshCurve);
    control("view").addEventListener("change", draw);
    control("fit").addEventListener("change", draw);

    async function compare(source) {
      refresh();
      const current = getSelection();
      if (source === "current" && !current) return;
      const selected = current && acute(current);
      const manual = source === "manual";
      const m = manual ? Number(winding.value) : selected.m;
      const j = manual ? Number(branch.value) : selected.j;
      const n = manual ? Number(start.value) : Math.max(2 * m + 1, selected.n);
      resetResults();
      activeSource = source;
      const job = revision;
      control("compare").disabled = true;
      control("manual").disabled = true;
      try {
        if (!Number.isSafeInteger(n) || n <= 2 * m || n > 120) {
          throw new Error("Choose an integer starting hinge count from " + (2 * m + 1) + " to 120.");
        }
        const nextLimit = branchLimit(m, j), nextRows = [];
        for (const count of [n, n + 1, 2 * n, 4 * n]) {
          output("status").textContent = "Computing N = " + count + "…";
          await new Promise(resolve => setTimeout(resolve, 0));
          refresh();
          if (job !== revision) return;
          nextRows.push(compareSize(count, nextLimit));
        }
        rows = nextRows; limit = nextLimit;
        size.replaceChildren(); table.replaceChildren();
        for (const row of rows) {
          size.add(new Option(String(row.n), String(row.n)));
          const tr = table.insertRow();
          for (const value of [row.n, row.k.toFixed(6), row.total.toFixed(6), row.scaledGap.toPrecision(6)]) {
            tr.insertCell().textContent = value;
          }
        }
        output("status").textContent = manual ? "Compared branch · m = " + m + " · j = " + j : "";
        output("modulus").textContent = limit.k.toFixed(8);
        output("torsion").textContent = limit.C.toFixed(8);
        output("correction").textContent = limit.A.toPrecision(7);
        const phase = !manual && Number.isFinite(selected.phaseFraction) ? selected.phaseFraction : 0;
        control("phase").value = String(2 * (phase - Math.floor(phase)));
        output("results").hidden = false;
        refreshCurve();
      } catch (error) {
        if (job === revision) {
          output("results").hidden = true; output("status").textContent = error.message;
        }
      } finally {
        if (job === revision) {
          control("compare").disabled = false; control("manual").disabled = false;
        }
      }
    }
    control("compare").addEventListener("click", () => compare("current"));
    control("manual").addEventListener("click", () => compare("manual"));
    refresh();
    return Object.freeze({ refresh });
  }

  global.KaleidocycleContinuumLab = Object.freeze({ create, branchLimit, compareSize, curveComparison });
})(typeof window === "undefined" ? globalThis : window);
