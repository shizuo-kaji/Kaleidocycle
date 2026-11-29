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
      <div class="field-grid">
        <label>Winding m<select data-control="winding"></select></label>
        <label>Closing index j<select data-control="branch"></select></label>
      </div>
      <label class="control" style="display:block">Starting hinge count N<input type="number" max="120" step="1" data-control="start"></label>
      <div class="button-grid control">
        <button type="button" class="primary-button" data-control="compare">Compare branch</button>
        <button type="button" class="ghost-button" data-control="use">Use Model lab</button>
      </div>
      <p class="hint" data-output="status" role="status"></p>
      <div data-output="results" hidden>
        <div style="overflow-x:auto"><table aria-label="Branch convergence by hinge count" style="width:100%;font-variant-numeric:tabular-nums;text-align:right">
          <thead><tr><th scope="col">N</th><th scope="col">k</th><th scope="col">Nμ</th><th scope="col">N²(Nμ − C)</th></tr></thead>
          <tbody></tbody>
        </table></div>
        <p class="hint" data-output="law"></p>
        <div class="field-grid control">
          <label>Hinges N<select data-control="size"></select></label>
          <label>Comparison<select data-control="view">
            <option value="curvature">Signed curvature</option>
            <option value="xy">Centre line · xy</option><option value="xz">Centre line · xz</option>
            <option value="yz">Centre line · yz</option>
          </select></label>
        </div>
        <label data-output="alignment" class="switch-row control" hidden><span>Rigidly align vertices</span><input type="checkbox" data-control="fit"></label>
        <label class="control" style="display:block">Normalised phase z₀ <output data-output="phase">0.00</output>
          <input type="range" data-control="phase" min="0" max="2" step="0.01" value="0"></label>
        <canvas role="img" aria-label="Discrete and smooth limit comparison" style="display:block;width:100%;aspect-ratio:540/344"></canvas>
        <p class="hint"><span style="color:#75bff2">● Discrete</span> · <span style="color:#c9f28c">━ Smooth limit</span></p>
        <p class="hint" data-output="error"></p>
      </div>`;
    const control = name => container.querySelector('[data-control="' + name + '"]');
    const output = name => container.querySelector('[data-output="' + name + '"]');
    const select = control("size");
    const table = container.querySelector("tbody");
    const canvas = container.querySelector("canvas");
    let rows = [], limit, curve, frame = 0, mirroredSource = false;
    const winding = control("winding"), branch = control("branch"), startInput = control("start");
    for (let m = 3; m <= 30; m += 1) winding.add(new Option(String(m), String(m)));
    function updateBranches(preferred) {
      const m = Number(winding.value);
      branch.replaceChildren();
      for (let j = 1; 2 * j < m; j += 1) branch.add(new Option(String(j), String(j)));
      branch.value = String(Math.min(Math.max(1, preferred), branch.length));
      startInput.min = String(2 * m + 1);
    }
    function showSelection() {
      output("results").hidden = true;
      output("status").textContent = "Compare N, N+1, 2N and 4N on the selected acute branch. "
        + (mirroredSource ? "For the Model lab mirror the table uses μ = π − μ*." : "The branch requires N > 2m.");
    }
    function useModelLab() {
      const selection = getSelection();
      winding.value = String(selection.m);
      updateBranches(selection.j);
      startInput.value = String(Math.max(Number(startInput.min), selection.n));
      mirroredSource = Boolean(selection.mirror);
      showSelection();
      if (selection.n < Number(startInput.min)) {
        output("status").textContent += " The right-angle endpoint is excluded; the comparison starts at N = " + startInput.min + ".";
      }
    }
    winding.addEventListener("change", () => {
      updateBranches(Number(branch.value));
      startInput.value = String(Math.max(Number(startInput.min), Number(startInput.value)));
      mirroredSource = false;
      showSelection();
    });
    branch.addEventListener("change", () => { mirroredSource = false; showSelection(); });
    startInput.addEventListener("input", showSelection);
    control("use").addEventListener("click", useModelLab);
    useModelLab();
    function draw() {
      const row = rows[select.selectedIndex];
      if (!row) return;
      const mode = control("view").value;
      output("alignment").hidden = mode === "curvature";
      const fitShape = control("fit").checked;
      plot(canvas, curve, mode, fitShape);
      output("error").textContent = mode === "curvature"
        ? "At the lattice sites, max |Nκ − f| = " + curve.curvatureError.toExponential(3)
          + ". The smooth cn profile is the limit with O(N⁻²) curvature error."
        : fitShape
          ? "3D RMS vertex error after rigid alignment: " + curve.alignedRms.toExponential(3)
            + ". The axis-aligned position estimate O(N⁻²) also bounds this least-squares error."
          : "Maximum 3D vertex error " + curve.positionError.toExponential(3)
            + " (edge length 1/N). Both curves start at the origin with the same frame. "
            + "The smooth frame ODE is integrated by RK4; this alignment gives O(N⁻¹) position error.";
    }
    function refreshCurve() {
      const row = rows[select.selectedIndex];
      if (!row) return;
      const phase = Number(control("phase").value);
      output("phase").textContent = phase.toFixed(2);
      curve = curveComparison(row, limit, phase);
      draw();
    }
    control("phase").addEventListener("input", () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(refreshCurve);
    });
    select.addEventListener("change", refreshCurve);
    control("view").addEventListener("change", draw);
    control("fit").addEventListener("change", draw);
    control("compare").addEventListener("click", async () => {
      const button = control("compare");
      button.disabled = true;
      output("results").hidden = true;
      try {
        const m = Number(winding.value), j = Number(branch.value);
        const start = Number(startInput.value);
        if (!startInput.checkValidity() || !Number.isSafeInteger(start) || start <= 2 * m || start > 120) {
          throw new Error("Choose an integer starting hinge count from " + (2 * m + 1) + " to 120.");
        }
        limit = branchLimit(m, j);
        for (const input of [winding, branch, startInput, control("use")]) input.disabled = true;
        rows = [];
        select.replaceChildren();
        table.replaceChildren();
        const sizes = [start, start + 1, 2 * start, 4 * start];
        for (const size of sizes) {
          output("status").textContent = "Computing the closed branch at N = " + size + "…";
          await new Promise(resolve => setTimeout(resolve, 0));
          const row = compareSize(size, limit);
          rows.push(row);
          select.add(new Option(String(size), String(size)));
          const tr = table.insertRow();
          for (const value of [size, row.k.toFixed(6), row.total.toFixed(6), row.scaledGap.toPrecision(6)]) {
            tr.insertCell().textContent = value;
          }
        }
        output("status").textContent = "m = " + m + ", j = " + j + " (closing angle −2πj). "
          + (mirroredSource ? "The table uses the acute representative, with μ = π − μ* for the selected mirror. " : "")
          + "For every N > 2m the total torsion Nμ strictly decreases to C.";
        output("law").textContent = "k → " + limit.k.toFixed(8) + " with error O(N⁻²). "
          + "Nμ = C + A/N² + O(N⁻⁴), with C = " + limit.C.toFixed(8)
          + " and A = " + limit.A.toPrecision(7) + ".";
        select.selectedIndex = 0;
        output("results").hidden = false;
        refreshCurve();
      } catch (error) {
        output("status").textContent = error.message;
        output("results").hidden = true;
      } finally {
        button.disabled = false;
        for (const input of [winding, branch, startInput, control("use")]) input.disabled = false;
      }
    });
    return Object.freeze({ useModelLab });
  }

  global.KaleidocycleContinuumLab = Object.freeze({ create, branchLimit, compareSize, curveComparison });
})(typeof window === "undefined" ? globalThis : window);
