/* Two short hinge samples in the same orientation as the planned FDM ring. */
(function (global) {
  "use strict";

  const Print = global.KaleidocyclePrint;

  // The returned mesh arrays and placements can go directly to Print.placed3MF.
  function prepare(builder, cfg, parts, plan) {
    const { matrices, parity } = plan;
    const meshes = {}, placements = [], owned = [];
    const keep = (solid) => { owned.push(solid); return solid; };

    function pair(name, vertical, left) {
      // The socket starts at the chosen vertical hinge. Its previous neighbour
      // shares that hinge and its next neighbour shares the horizontal hinge.
      const fork = (parity + (vertical ? -1 : 1) + matrices.length) % matrices.length;
      const normal = vertical ? [-1, 0, 0] : [1, 0, 0];
      const offset = vertical ? -14 : cfg.edge_length - 14;
      const placed = [], group = [];
      for (const [part, index] of [["socket", parity], ["fork", fork]]) {
        const key = name + "_" + part;
        const cut = keep(parts[part].trimByPlane(normal, offset));
        const matrix = matrices[index].slice();
        const solid = keep(cut.transform(matrix));
        if (solid.status() !== "NoError" || solid.isEmpty() ||
            Math.abs(solid.boundingBox().min[2]) > 1e-6 || solid.decompose().map(keep).length !== 1) {
          throw new Error(`Could not make a single solid ${name} ${part} on the bed.`);
        }
        global.KaleidocycleFdm.checkLayers(cut);
        meshes[key] = Print.meshArrays(cut);
        placements.push({ key, matrix });
        placed.push(solid);
        group.push({ ...meshes[key], matrix });
      }
      const gap = placed[0].minGap(placed[1], cfg.clearance + 0.02);
      if (!Number.isFinite(gap) || gap + 0.002 < cfg.clearance) {
        throw new Error(`The ${name} trial hinge has too little clearance.`);
      }
      const { lo, hi } = Print.bounds(group);
      for (const { matrix } of group) {
        matrix[12] += left - lo[0];
        matrix[13] -= (lo[1] + hi[1]) / 2;
      }
      return left + hi[0] - lo[0];
    }

    try {
      const right = pair("vertical", true, 0);
      const width = pair("horizontal", false, right + 6);
      for (const { matrix } of placements) matrix[12] -= width / 2;
      const { lo, hi } = Print.bounds(placements.map(({ key, matrix }) => ({ ...meshes[key], matrix })));
      return { meshes, placements, size: hi.map((value, i) => value - lo[i]) };
    } finally {
      for (const item of owned) item.delete();
    }
  }

  global.KaleidocycleFdmTrials = Object.freeze({ prepare });
})(typeof window === "undefined" ? globalThis : window);
