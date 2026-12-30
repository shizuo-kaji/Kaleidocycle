/* Offline catalogue browser for Kaleidocycle Studio. */
(function () {
  "use strict";

  const general = "General rings";
  const torsion = "Torsion & energy";
  const knots = "Knots & ribbons";
  const contact = "Contact & curvature";
  const all = "All examples";
  const printing = "3D print";

  function location(entry, metadata) {
    const family = metadata.family_parameters || {};
    if (metadata.curvature_sign_changes != null) return [contact, "Curvature sign changes"];
    if (metadata.time_from_contact != null) return [contact, "First mKdV flow"];
    if (metadata.embedded === false) return [contact, "Self-intersecting configurations"];
    if (metadata.contact_crossing_word) return [knots, "Planar resolutions"];
    if (metadata.knot === "unknot") return [knots, "Unknotted ribbons"];
    if (metadata.knot) {
      const section = /^T\(\d+,\s*\d+\)$/.test(metadata.knot) ? metadata.knot + " torus knots" : metadata.knot;
      return [knots, section];
    }
    if (entry.kind === "mobius") return [torsion, "Möbius maxima"];
    if (entry.kind === "critical") {
      if (2 * family.m === entry.n) return [torsion, "Right-angle circles"];
      if (family.m === 3 && family.j === 1) return [torsion, "Principal family"];
      return [torsion, "Other critical circles"];
    }
    if (entry.kind === "generic") return [general, entry.oriented ? "Oriented" : "Anti-oriented"];
    return [general, "Other configurations"];
  }

  function normalise(value) {
    return value.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase()
      .replace(/\s*([=,])\s*/g, "$1").replace(/\(\s+/g, "(").replace(/\s+\)/g, ")").trim();
  }

  const element = (id) => document.getElementById(id);
  function node(tag, text, className) {
    const result = document.createElement(tag);
    if (text != null) result.textContent = text;
    if (className) result.className = className;
    return result;
  }

  function thumbnail(vertices, large = false) {
    if (!Array.isArray(vertices) || vertices.length < 2 ||
        !vertices.every((p) => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite))) return null;
    // Orthographic projection of the centre line in an oblique view.
    const points = vertices.map(([x, y, z]) => [
      (x - y) / Math.sqrt(2), (x + y - 2 * z) / Math.sqrt(6), x + y + z,
    ]);
    const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
    const left = Math.min(...xs), right = Math.max(...xs);
    const top = Math.min(...ys), bottom = Math.max(...ys);
    const [width, height, pad] = large ? [320, 220, 20] : [56, 40, 4];
    const scale = Math.min((width - 2 * pad) / (right - left || 1), (height - 2 * pad) / (bottom - top || 1));
    const canvas = node("canvas", null, large ? "lab-curve" : "library-thumb");
    canvas.width = 2 * width;
    canvas.height = 2 * height;
    canvas.setAttribute("aria-hidden", "true");
    const g = canvas.getContext("2d");
    if (!g) return null;
    g.scale(2, 2);
    g.translate(width / 2, height / 2);
    g.scale(scale, scale);
    g.translate(-(left + right) / 2, -(top + bottom) / 2);
    const edges = points.slice(1).map((p, i) => [points[i], p, i]);
    edges.sort(([a, b], [c, d]) => (a[2] + b[2]) - (c[2] + d[2]));
    g.lineCap = "round";
    const stroke = large ? 3 : 1.5;
    for (const [a, b, i] of edges) {
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const pixels = Math.hypot(dx, dy) * scale;
      // Leave neighbouring edges joined at their common vertex. The dark
      // stroke separates near and far strands only inside a projected edge.
      if (pixels > 2 * (stroke + 1)) {
        const inset = (stroke + 1) / pixels;
        g.beginPath();
        g.moveTo(a[0] + inset * dx, a[1] + inset * dy);
        g.lineTo(b[0] - inset * dx, b[1] - inset * dy);
        g.lineWidth = (stroke * 2 + 0.5) / scale; g.strokeStyle = "#101713"; g.stroke();
      }
      g.beginPath();
      g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]);
      g.lineWidth = stroke / scale;
      g.strokeStyle = large ? `hsl(${90 + 115 * i / edges.length} 66% 70%)` : "#a9dfbb";
      g.stroke();
      if (large && edges.length <= 30) {
        g.fillStyle = "#eff5ee";
        for (const [x, y] of [a, b]) {
          g.beginPath();
          g.arc(x, y, 3.5 / scale, 0, 2 * Math.PI);
          g.fill();
        }
      }
    }
    return canvas;
  }

  function create(catalogue, samples, getTitle, onChoose, selectSource, customiseFamily, presets = []) {
    const dialog = element("exampleLibrary");
    const search = element("exampleSearch");
    const nav = element("exampleTopics");
    const list = element("exampleList");
    // Keep the saved duals available to existing links. The Mirror action
    // already produces these knots from their partners in the library.
    const entries = catalogue.filter((entry) => {
      const sample = samples[entry.name];
      return sample && !sample.metadata?.knot?.startsWith("mirror of ");
    }).map((entry) => {
      const data = samples[entry.name];
      const metadata = data.metadata || {};
      const [topic, section] = location(entry, metadata);
      const title = getTitle(entry.name, data);
      const orientation = entry.oriented ? "oriented" : "anti-oriented";
      const details = [orientation];
      if (Number.isFinite(metadata.self_linking)) details.push("SL = " + metadata.self_linking);
      const terms = [entry.name, title, topic, section, "K" + entry.n, "N=" + entry.n,
        ...details, metadata.description || ""];
      return { key: entry.name, n: entry.n, title, topic, section, family: metadata.family_parameters, details: details.join(" · "),
        orientation, terms: normalise(terms.join(" ")), preview: thumbnail(data.curve) };
    }).sort((a, b) => a.n - b.n || a.title.localeCompare(b.title));

    // Print entries carry their own build settings. Do not insert synthetic
    // samples in the JSON catalogue or change the user's model on browse.
    for (const { key, n, m, j, edge, width, size, grams } of presets) {
      const family = { family: "cn", N: n, m, j, phase: 0 };
      const title = `K${n} · Γ(${m}, ${j})`;
      const orientation = m % 2 ? "anti-oriented" : "oriented";
      const section = "Ribbon · P2S";
      const details = `${size} mm · ≈${grams} g`;
      const terms = normalise(`${title} N=${n} m=${m} j=${j} ${orientation} ${printing} FDM PLA ${section}`);
      entries.push({ key, n, title, topic: printing, section, details, family, orientation, terms,
        tooltip: `Open in 3D print with a ${edge} mm edge, ${width} mm hinges and 0.40 mm clearance. Estimated PLA includes supports.` });
    }

    let topic = all;
    let activeKey = "";
    let opener;
    const sizes = new Map([[all, entries.length]]);
    for (const entry of entries) sizes.set(entry.topic, (sizes.get(entry.topic) || 0) + 1);

    function render() {
      for (const button of nav.children) {
        button.setAttribute("aria-pressed", String(button.dataset.topic === topic));
      }
      const query = normalise(search.value);
      const hingeCount = /^(?:n=|k)?(\d+)$/.exec(query);
      const words = hingeCount ? [] : query.split(/\s+/).filter(Boolean);
      const groups = new Map();
      let count = 0;
      for (const entry of entries) {
        if (topic !== all && entry.topic !== topic) continue;
        if (hingeCount && entry.n !== Number(hingeCount[1])) continue;
        if (!words.every((word) => word === "oriented" || word === "anti-oriented"
          ? entry.orientation === word : entry.terms.includes(word))) continue;
        const group = topic === all ? entry.topic + " / " + entry.section : entry.section;
        if (!groups.has(group)) groups.set(group, []);
        groups.get(group).push(entry);
        count++;
      }
      element("exampleCount").textContent = count + (count === 1 ? " example" : " examples");
      list.replaceChildren();
      if (!count) {
        list.append(node("p", "No matching examples. Try another name or hinge count.", "library-empty"));
      }
      for (const [heading, group] of [...groups].sort(([a], [b]) => a.localeCompare(b))) {
        const section = node("details");
        section.open = Boolean(query) || groups.size === 1 || group.some((entry) => entry.key === activeKey);
        const summary = node("summary", heading);
        summary.append(node("small", String(group.length)));
        section.append(summary);
        for (const entry of group) {
          const button = node("button", null, "library-example");
          button.type = "button";
          button.dataset.key = entry.key;
          const label = node("span", entry.title);
          label.append(node("small", entry.details));
          if (entry.tooltip) button.title = entry.tooltip;
          if (!entry.preview && entry.topic === printing) {
            const { N, m, j } = entry.family;
            const circle = window.KaleidocycleFamilies.criticalCircle(N, m, j);
            entry.family.phase_period = circle.family.phasePeriod;
            const model = new window.Kaleidocycle.Model({ n: N, hinges: circle.binormals(0) });
            entry.preview = thumbnail(model.displayVertices());
          }
          if (entry.preview) button.append(entry.preview);
          button.append(label);
          if (entry.key === activeKey) {
            button.setAttribute("aria-current", "true");
            button.append(node("span", "Reload", "loaded"));
          }
          const row = node("div", null, "library-row");
          row.append(button);
          const { family } = entry;
          if (family?.family === "cn" || family?.family === "torus_knot") {
            const customise = node("button", "Customise", "customise-example");
            customise.type = "button";
            customise.setAttribute("aria-label", "Customise " + entry.title + " in Model lab");
            customise.addEventListener("click", () => {
              customiseFamily(family);
              selectSource(element("labTab"));
              element("labTab").focus();
            });
            row.append(customise);
          }
          section.append(row);
        }
        list.append(section);
      }
      element("exampleResults").scrollTop = 0;
    }

    for (const name of [all, printing, general, torsion, knots, contact]) {
      if (!sizes.has(name)) continue;
      const button = node("button", name);
      button.type = "button";
      button.dataset.topic = name;
      button.setAttribute("aria-label", name + " (" + sizes.get(name) + ")");
      button.append(node("small", String(sizes.get(name))));
      button.addEventListener("click", () => {
        topic = name;
        search.value = "";
        render();
      });
      nav.append(button);
    }
    search.addEventListener("input", () => {
      topic = all;
      render();
    });
    search.addEventListener("keydown", (event) => {
      if (event.isComposing || !search.value.trim()) return;
      const buttons = list.querySelectorAll(".library-example");
      if (event.key === "ArrowDown" && buttons.length) {
        event.preventDefault();
        buttons[0].focus();
      } else if (event.key === "Enter" && buttons.length === 1) {
        event.preventDefault();
        buttons[0].click();
      }
    });
    list.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-key]");
      if (button && onChoose(button.dataset.key)) dialog.close();
    });
    element("closeLibrary").addEventListener("click", () => dialog.close());
    // Browsers without closedby="any" do not close a dialog from its backdrop.
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      const inside = event.clientX >= box.left && event.clientX <= box.right &&
        event.clientY >= box.top && event.clientY <= box.bottom;
      if (!inside) dialog.close();
    });
    dialog.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        dialog.close();
      }
    });
    dialog.addEventListener("close", () => opener.focus({ preventScroll: true }));

    return function open(key, button) {
      opener = button;
      activeKey = key;
      topic = entries.find((entry) => entry.key === key)?.topic || all;
      search.value = "";
      render();
      const lab = button.id === "openLab";
      dialog.showModal();
      selectSource(element(lab ? "labTab" : "examplesTab"));
      if (lab) {
        element("labTab").focus({ preventScroll: true });
        return;
      }
      list.querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest" });
      const focusTarget = window.matchMedia("(max-width: 680px)").matches
        ? nav.querySelector('[aria-pressed="true"]') : search;
      focusTarget?.focus({ preventScroll: true });
    };
  }

  window.KaleidocycleExampleLibrary = { create, thumbnail };
})();
