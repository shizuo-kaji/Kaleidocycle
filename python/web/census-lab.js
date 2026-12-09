/* The complete list of critical circles Γ(m, j): a chart of their torsion
 * angles from which any of them can be loaded. Load after families.js and
 * axial-lab.js.
 */
(function initialiseCensusLab(global) {
  "use strict";

  const Families = global.KaleidocycleFamilies;
  const TAU = 2 * Math.PI;
  const OVERVIEW = [6, 24];
  // The list has about N²/8 circles, each a root of the closing angle.
  const LIMIT = 100;
  const circlesOf = (n) => (n > LIMIT ? [] : Families.criticalCircles(n));
  const palette = ["#c9f28c", "#75bff2", "#f1bc6a", "#e58fb7", "#8be0cf", "#b7a3f5"];
  const muted = "#98a59b", ink = "#eff5ee", amber = "#f1bc6a";
  const line = "rgba(233, 245, 235, 0.22)", faint = "rgba(233, 245, 235, 0.08)";
  const subscript = (value) =>
    String(value).replace(/\d/g, (digit) => "₀₁₂₃₄₅₆₇₈₉"[digit]);
  const circleName = (entry) => `Γ${subscript(entry.winding)},${subscript(entry.level)}`;
  const levelColour = (level) => palette[(level - 1) % palette.length];

  function criticalType(entry) {
    const [positive, negative] = entry.inertia;
    if (entry.n === 6) return "whole configuration space";
    if (negative === 0) return "local minimum of μ";
    if (positive === 0) return "local maximum of μ";
    return `saddle of index ${negative}`;
  }

  function summary(n) {
    if (n > LIMIT) return `N = ${n} · the list is computed for N ≤ ${LIMIT}`;
    const circles = circlesOf(n);
    const anti = circles.filter((entry) => entry.sign === -1).length;
    if (!circles.length) return `N = ${n} · no regular critical ring`;
    if (n === 6) return "N = 6 · one circle, the classical Kaleidocycle";
    return `N = ${n} · ${circles.length} critical circles · ` +
      `${anti} anti-oriented, ${circles.length - anti} oriented`;
  }

  function surface(canvas) {
    const width = Math.max(220, Math.round(canvas.clientWidth || 320));
    const height = Math.max(160, Math.round(canvas.clientHeight || 232));
    const ratio = Math.min(global.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    context.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    return { context, width, height };
  }

  function drawMarker(context, x, y, entry, radius) {
    const colour = levelColour(entry.level);
    context.lineWidth = 1.3;
    context.strokeStyle = colour;
    context.fillStyle = colour;
    context.beginPath();
    if (entry.sign === -1) {
      context.arc(x, y, radius, 0, TAU);
      context.fill();
    } else {
      context.rect(x - radius, y - radius, 2 * radius, 2 * radius);
      context.stroke();
    }
  }

  /** Draw the chart and return the screen positions of its markers. */
  function draw(canvas, { overview, n, current, selected }) {
    const { context, width, height } = surface(canvas);
    const left = 30, right = width - 10, top = 22, bottom = height - 18;
    const [low, high] = overview ? OVERVIEW : [3, Math.max(3, n - 3)];
    const span = Math.max(1, high - low);
    const xOf = (value) => high === low
      ? 0.5 * (left + right)
      : left + 8 + ((right - left - 16) * (value - low)) / span;
    const yOf = (angle) => bottom - ((bottom - top) * angle) / Math.PI;
    context.strokeStyle = line;
    context.lineWidth = 1;
    context.strokeRect(left, top, right - left, bottom - top);
    context.setLineDash([3, 4]);
    context.beginPath();
    context.moveTo(left, yOf(Math.PI / 2));
    context.lineTo(right, yOf(Math.PI / 2));
    context.stroke();
    context.setLineDash([]);
    context.fillStyle = muted;
    context.textAlign = "right";
    context.fillText("1", left - 4, top + 4);
    context.fillText("0.5", left - 4, yOf(Math.PI / 2) + 3);
    context.fillText("0", left - 4, bottom + 2);
    context.textAlign = "left";
    context.fillText("μ/π", 2, 10);
    const tick = Math.max(1, Math.ceil(span / 9));
    context.textAlign = "center";
    for (let value = low; value <= high; value += tick) {
      context.fillText(String(value), xOf(value), height - 5);
    }
    const across = overview ? "across: hinges N" : "across: winding m";
    context.textAlign = "right";
    context.fillText(across, right, 12);

    const columns = overview
      ? Array.from({ length: high - low + 1 }, (_, index) => low + index)
      : [n];
    const markers = [];
    for (const size of columns) {
      for (const entry of circlesOf(size)) {
        markers.push({
          entry,
          x: xOf(overview ? size : entry.winding),
          y: yOf(entry.torsionAngle),
        });
      }
    }
    if (overview) {
      // The envelopes of the minima Γ(3, 1) and of the maxima Γ(N − 3, 1).
      for (const pick of [(list) => list[0], (list) => list.at(-1)]) {
        context.strokeStyle = line;
        context.beginPath();
        columns.forEach((size, index) => {
          const entry = pick(circlesOf(size));
          const x = xOf(size), y = yOf(entry.torsionAngle);
          if (index === 0) context.moveTo(x, y);
          else context.lineTo(x, y);
        });
        context.stroke();
      }
      if (n >= low && n <= high) {
        context.fillStyle = faint;
        context.fillRect(xOf(n) - 5, top, 10, bottom - top);
      }
    }
    const radius = overview || markers.length > 120 ? 2.4 : markers.length > 40 ? 3 : 3.8;
    for (const marker of markers) drawMarker(context, marker.x, marker.y, marker.entry, radius);
    const ring = (entry, colour, size) => {
      const marker = markers.find((item) => item.entry === entry);
      if (!marker) return;
      context.strokeStyle = colour;
      context.lineWidth = 1.6;
      context.beginPath();
      context.arc(marker.x, marker.y, radius + size, 0, TAU);
      context.stroke();
    };
    if (selected && selected !== current) ring(selected, ink, 3);
    if (current) ring(current, amber, 4.5);

    // Legend: the colour is the number of turns j about the axis. The colours
    // repeat beyond the palette, and the legend stops short of the axis label.
    const levels = Math.max(1, ...markers.map((marker) => marker.entry.level));
    context.textAlign = "left";
    let x = left + 4;
    context.fillStyle = muted;
    context.fillText("j", x, 12);
    x += 10;
    const room = right - context.measureText(across).width - 22 - x;
    const shown = Math.max(1, Math.min(levels, palette.length, Math.floor(room / 24)));
    for (let level = 1; level <= shown; level += 1) {
      context.fillStyle = levelColour(level);
      context.beginPath();
      context.arc(x + 3, 9, 3, 0, TAU);
      context.fill();
      context.fillStyle = muted;
      context.fillText(String(level), x + 9, 12);
      x += 24;
    }
    if (levels > shown) context.fillText("…", x, 12);
    return markers;
  }

  function create({ container, getCircle, getState, onSelect }) {
    container.innerHTML = `
      <p class="lab-info" data-c="summary"></p>
      <label class="control"><span class="label-line">Chart</span><select data-c="mode">
        <option value="ring">Circles of the current hinge count</option>
        <option value="overview">All hinge counts 6–24</option></select></label>
      <canvas data-c="chart" role="img" tabindex="0"
        style="width:100%;height:232px;display:block;margin-top:9px;cursor:pointer;border:1px solid var(--line);border-radius:11px;background:var(--panel-solid)"></canvas>
      <p class="hint">Discs are anti-oriented, squares oriented. Select a marker to load that circle.</p>
      <label class="control" data-c="pickerControl"><span class="label-line">Circle</span>
        <select data-c="picker" aria-label="Critical circle"></select></label>
      <dl class="analysis-values" data-c="details" hidden>
        <div><dt>Circle</dt><dd data-c="name"></dd></div>
        <div><dt>Torsion μ/π</dt><dd data-c="torsion"></dd></div>
        <div><dt>Orientation</dt><dd data-c="sign"></dd></div>
        <div><dt>Modulus k</dt><dd data-c="modulus"></dd></div>
        <div><dt>Hessian inertia</dt><dd data-c="inertia"></dd></div>
        <div><dt>Critical type</dt><dd data-c="type"></dd></div>
        <div><dt>Centre line</dt><dd data-c="knot"></dd></div>
        <div><dt>Mirror dual</dt><dd data-c="dual"></dd></div>
      </dl>
      <p class="hint" data-c="status" role="status"></p>
      <details class="theory-note"><summary>The complete list</summary>
        <p>For N ≥ 7 every regular closed torsion-critical ring lies, up to a rotation, on one of the circles Γm,j with 3 ≤ m ≤ N − 3, σ = (−1)ᵐ and 1 ≤ j &lt; min(m, N − m)/2. Γm,j is the cn family of winding m whose centre line turns j times about its axis.</p>
        <p>Its torsion Hessian has inertia (N − m − 3, m − 3, 1). So the regular local minima of μ form Γ3,1 alone, the regular local maxima form its mirror image ΓN−3,1, and every other circle is a saddle whose index m − 3 grows with the winding. Mirror duality exchanges Γm,j and ΓN−m,j, which is the symmetry of the chart about μ = π/2.</p>
        <p data-c="six">For six hinges the single circle Γ3,1 is the whole anti-oriented configuration space: the classical Kaleidocycle closes only at μ = π/2, and no regular oriented ring with six hinges exists.</p>
      </details>`;
    const ui = Object.fromEntries(
      [...container.querySelectorAll("[data-c]")].map((item) => [item.dataset.c, item]));
    let markers = [], selected = null, hovered = null, shownN = null;
    let drawnKey = "", pickerKey = "";

    const modelOf = () => {
      const state = getState();
      return state?.model ?? state;
    };
    const currentEntry = () => {
      const circle = getCircle(), model = modelOf();
      if (!circle || !model || circle.n !== model.n) return null;
      return circlesOf(circle.n).find((entry) =>
        entry.winding === circle.winding && entry.level === circle.level) || null;
    };

    function showDetails(entry) {
      ui.details.hidden = !entry;
      if (!entry) return;
      const topology = global.KaleidocycleAxialLab?.classifyCircle(entry);
      ui.name.textContent = `${circleName(entry)} · N = ${entry.n}`;
      ui.torsion.textContent = (entry.torsionAngle / Math.PI).toFixed(6);
      ui.sign.textContent = entry.sign === 1 ? "oriented · σ = +1" : "anti-oriented · σ = −1";
      ui.modulus.textContent = entry.modulus.toFixed(6);
      ui.inertia.textContent = `(${entry.inertia.join(", ")})`;
      ui.type.textContent = criticalType(entry);
      ui.knot.textContent = !topology ? "—"
        : topology.knot || (topology.embedded === false ? "self-intersecting" : `${entry.level}-strand braid`);
      ui.dual.textContent = 2 * entry.winding === entry.n
        ? "itself"
        : circleName({ winding: entry.n - entry.winding, level: entry.level });
    }

    function fillPicker(n, current) {
      const circles = circlesOf(n);
      ui.pickerControl.hidden = !circles.length;
      ui.picker.replaceChildren(...circles.map((entry, index) => {
        const option = document.createElement("option");
        option.value = String(index);
        option.textContent = `${circleName(entry)} · μ = ${(entry.torsionAngle / Math.PI).toFixed(4)}π · ${criticalType(entry)}`;
        return option;
      }));
      if (!current) {
        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "Choose a circle…";
        ui.picker.prepend(placeholder);
        ui.picker.value = "";
      } else {
        ui.picker.value = String(circles.indexOf(current));
      }
    }

    function render() {
      const model = modelOf();
      if (!model) return;
      const n = model.n;
      const overview = ui.mode.value === "overview";
      const current = currentEntry();
      if (shownN !== n) {
        shownN = n;
        selected = null;
        hovered = null;
      }
      // This runs with every frame of a flow: redraw only when something changed.
      const circles = circlesOf(n);
      const marked = hovered || selected;
      const key = [n, overview, circles.indexOf(current), marked ? `${marked.n}:${marked.winding}:${marked.level}` : "",
        ui.chart.clientWidth, ui.chart.clientHeight].join("|");
      if (key === drawnKey) return;
      drawnKey = key;
      ui.summary.textContent = summary(n);
      ui.six.hidden = n !== 6;
      markers = draw(ui.chart, { overview, n, current, selected: marked });
      ui.chart.setAttribute("aria-label", overview
        ? "Torsion angles of all critical circles for 6 to 24 hinges"
        : `Torsion angles of the ${circles.length} critical circles with ${n} hinges, by winding`);
      if (pickerKey !== `${n}|${circles.indexOf(current)}`) {
        pickerKey = `${n}|${circles.indexOf(current)}`;
        fillPicker(n, current);
      }
      showDetails(marked || current);
      ui.status.textContent = current || n > LIMIT ? ""
        : circles.length
          ? "The current pose is not on one of these circles."
          : "Regular critical rings need at least six hinges.";
      if (overview && (n < OVERVIEW[0] || n > OVERVIEW[1])) {
        ui.status.textContent += ` This chart stops at N = ${OVERVIEW[1]}.`;
      }
    }

    function nearest(event) {
      const box = ui.chart.getBoundingClientRect();
      const x = event.clientX - box.left, y = event.clientY - box.top;
      let best = null, distance = 14;
      for (const marker of markers) {
        const d = Math.hypot(marker.x - x, marker.y - y);
        if (d < distance) {
          distance = d;
          best = marker.entry;
        }
      }
      return best;
    }

    function load(entry) {
      if (!entry) return;
      selected = entry;
      hovered = null;
      onSelect?.(entry);
      render();
    }

    ui.chart.addEventListener("pointermove", (event) => {
      const entry = nearest(event);
      if (entry === hovered) return;
      hovered = entry;
      render();
    });
    ui.chart.addEventListener("pointerleave", () => {
      if (!hovered) return;
      hovered = null;
      render();
    });
    ui.chart.addEventListener("click", (event) => load(nearest(event)));
    ui.chart.addEventListener("keydown", (event) => {
      // Arrow keys step through the circles of the current hinge count; Enter loads.
      const model = modelOf();
      if (!model) return;
      const circles = circlesOf(model.n);
      if (!circles.length) return;
      const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
      if (step) {
        event.preventDefault();
        const index = circles.indexOf(selected || currentEntry());
        selected = circles[(Math.max(index, 0) + step + circles.length) % circles.length];
        if (index < 0) selected = circles[0];
        render();
      } else if (event.key === "Enter" && selected) {
        event.preventDefault();
        load(selected);
      }
    });
    ui.picker.addEventListener("change", () => {
      const model = modelOf();
      if (!model || ui.picker.value === "") return;
      load(circlesOf(model.n)[Number(ui.picker.value)]);
    });
    ui.mode.addEventListener("change", render);
    render();
    return { refresh: render };
  }

  global.KaleidocycleCensusLab = Object.freeze({ create, criticalType, circleName, summary });
})(typeof window === "undefined" ? globalThis : window);
