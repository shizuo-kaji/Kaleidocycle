#!/usr/bin/env node
/*
 * Node checks of printmodel.js (the 3D-print links of Kaleidocycle Studio)
 * against the build123d models of src/kaleidocycle/cad.py:
 *
 *   node web/test_print.js
 *
 * Reference volumes and bounding boxes were computed with build123d; the
 * clearance references are those of cad_check.check_kaleidocycle_clearance.
 */
"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");
const vm = require("vm");
const zlib = require("zlib");

const here = __dirname;
const manifoldScript = path.join(here, "vendor", "manifold-classic.js");
globalThis.document = { currentScript: { src: pathToFileURL(manifoldScript).href } };
vm.runInThisContext(fs.readFileSync(manifoldScript, "utf8"), {
  filename: manifoldScript,
  importModuleDynamically: vm.constants.USE_MAIN_CONTEXT_DEFAULT_LOADER,
});
delete globalThis.document;
require(path.join(here, "sim.js"));
const Print = require(path.join(here, "printmodel.js"));
const { Model } = globalThis.Kaleidocycle;
const sample = (name) => JSON.parse(
  fs.readFileSync(path.join(here, "..", "data", "kaleidocycles", `${name}.json`), "utf8"),
);

// build123d volumes (mm³) and bounding boxes (mm) with the current defaults.
const K7 = 1.2709341212741452;
const REFERENCE = {
  pin_k7: {
    config: { torsion_angle: K7 },
    plate: { volume: 3197.76, min: [-21.53, -20.9, 0], max: [21.53, 20.9, 35.7] },
    pin: { volume: 385.19, min: [-21.5, -1.85, -1.85], max: [21.5, 1.85, 1.85] },
  },
  pin_60deg_w36: {
    config: { torsion_angle: Math.PI / 3, ribbon_width: 36, edge_length: 24, num_knuckles: 3 },
    plate: { volume: 2264.02, min: [-18.04, -16.19, 0], max: [18.04, 16.19, 30.7] },
    pin: { volume: 322.03, min: [-18, -1.85, -1.85], max: [18, 1.85, 1.85] },
  },
  cone_k7: {
    config: { torsion_angle: K7, hinge_type: "cone" },
    plate: { volume: 3421.65, min: [-21.53, -20.9, 0], max: [21.53, 20.9, 34.7] },
  },
  ring_k7: {
    config: { torsion_angle: K7, with_ring: true },
    plate: { volume: 2950.08, min: [-21.53, -20.9, 0], max: [21.53, 20.9, 35.7] },
    ring: { volume: 167.13, min: [-8.6, -8.6, 9.6], max: [8.6, 8.6, 11.6] },
  },
  pin_mirror: {
    config: { torsion_angle: Math.PI - K7 },
    plate: { volume: 3197.77, min: [-21.53, -21.53, 0], max: [21.53, 21.53, 35.7] },
  },
};

const close = (actual, expected, tolerance, label) => {
  assert.ok(
    Math.abs(actual - expected) <= tolerance,
    `${label}: ${actual} differs from ${expected} by more than ${tolerance}`,
  );
};

async function checkAssembly3MF(withRing) {
  // Use an asymmetric off-centre test solid so a second centring of the
  // link, a transposed matrix or an inverted axis will all be detected.
  const mesh = {
    positions: new Float32Array([1, 2, 3, 6, 2, 3, 1, 10, 3, 1, 2, 24]),
    indices: new Uint32Array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]),
  };
  // An offset ornament verifies that it shares the link frame and contributes to the bounds.
  const ring = withRing ? { ...mesh, positions: mesh.positions.map((v) => v + 30) } : null;
  const model = new Model(sample("principal_k7_minimum"));
  const placements = placementsOf({ points: model.displayVertices(), binormals: model.binormals }, 29);
  const matrices = placements.map((p) => Print.placementMatrix(p, 1, 3.2));
  const archive = await Print.assembly3MF({ title: "K7 & test", mesh, ring, matrices });
  const xml = inflate(Buffer.from(archive))["3D/3dmodel.model"];
  assert.ok(xml.includes("K7 &amp; test"));
  assert.strictEqual(xml.match(/<mesh>/g).length, 1);
  assert.strictEqual(xml.match(/<triangle /g).length, (withRing ? 8 : 4) * model.n);
  assert.strictEqual(xml.match(/<item /g).length, 1);
  assert.ok(!xml.includes("<components>"));
  const item = xml.match(/<item objectid="1" transform="([^"]+)"/)[1].split(" ").map(Number);
  assert.deepEqual(item.slice(0, 9), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const placed = [...xml.matchAll(/<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"/g)]
    .map((m) => m.slice(1).map((v, axis) => Number(v) + item[axis + 9]));
  const expected = matrices.flatMap((matrix) => (ring ? [mesh, ring] : [mesh]).flatMap((part) =>
    Array.from({ length: part.positions.length / 3 }, (_, i) =>
      Print.transformPoint(matrix, part.positions.subarray(3 * i, 3 * i + 3)))));
  assert.equal(placed.length, expected.length);
  for (const [i, point] of expected.entries()) {
    point.forEach((v, axis) => close(placed[i][axis] - placed[0][axis],
      v - expected[0][axis], 1e-8, "assembled 3MF link placement"));
  }
  for (let axis = 0; axis < 3; axis += 1) {
    const values = placed.map((p) => p[axis]);
    const min = Math.min(...values);
    if (axis === 2) close(min, 0, 1e-8, "assembly rests on the bed");
    else close((min + Math.max(...values)) / 2, Print.BED_CENTRE[axis], 1e-8, "assembly centred");
  }
}

function checkConfig() {
  const cfg = Print.config();
  close(cfg.fixedBoreRadius, 2.09, 1e-12, "fixed bore");
  close(cfg.freeBoreRadius, 2.3, 1e-12, "free bore");
  close(cfg.freeBoreFlatHeight, 2.6, 1e-12, "free bore flat");
  assert.strictEqual(cfg.hingeGap, 0.4);
  assert.strictEqual(Print.config({ hinge_type: "cone" }).hingeGap, 0.2);
  assert.strictEqual(Print.config({ hinge_gap: 0.3 }).hingeGap, 0.3);
  Print.validate(cfg);
  assert.throws(() => Print.validate(Print.config({ hinge_gap: NaN })), /knuckle gap/);
  assert.throws(() => Print.validate(Print.config({ pin_fit_clearance: -1.5 })), /fit clearance/);
  assert.throws(() => Print.validate(Print.config({ pin_clearance: 0.6 })), /wall/);
  assert.throws(() => Print.validate(Print.config({ hinge_type: "cone", snap_gap: -0.1 })), /snap gap/);
  const snap = Print.config({ hinge_type: "cone" });
  assert.throws(() => Print.validate(Print.config({ hinge_type: "cone", hinge_gap: snap.coneHeight })),
    /cone tips reach/);
  assert.throws(() => Print.validate(Print.config({ with_ring: true, ring_gap: 0 })), /ring gap/);
  assert.throws(() => Print.validate(Print.config({ edge_length: 6 })), /edge length/);
  assert.throws(() => Print.config({ nonsense: 1 }), /unknown/);
  const { bottom, top } = Print.knuckleIntervals(cfg);
  assert.strictEqual(bottom.length, 3);
  assert.strictEqual(top.length, 2);
}

function checkParts(builder) {
  for (const [name, reference] of Object.entries(REFERENCE)) {
    const cfg = Print.config(reference.config);
    const parts = builder.unit(cfg);
    if (cfg.usesPins) parts.pin = builder.pin(cfg);
    for (const [part, expected] of Object.entries(reference)) {
      if (part === "config") continue;
      const solid = parts[part];
      assert.ok(solid, `${name}: missing ${part}`);
      assert.strictEqual(solid.status(), "NoError", `${name}.${part} is not a valid solid`);
      // Circles are polygons with 64-128 sides: volumes agree to 0.2 %.
      close(solid.volume() / expected.volume, 1, 2e-3, `${name}.${part} volume`);
      const box = solid.boundingBox();
      for (let axis = 0; axis < 3; axis += 1) {
        close(box.min[axis], expected.min[axis], 0.02, `${name}.${part} min[${axis}]`);
        close(box.max[axis], expected.max[axis], 0.02, `${name}.${part} max[${axis}]`);
      }
    }
    Object.values(parts).forEach((solid) => solid.delete());
  }
}

async function checkStudioDesigns(builder) {
  const integral = { hinge_type: "integral" };
  const defaults = Print.config(integral);
  assert.strictEqual(defaults.hingeGap, 0.7);
  assert.strictEqual(defaults.usesPins, false);
  assert.throws(() => Print.validate(Print.config({ ...integral, pin_clearance: 0 })), /clearance/);
  assert.throws(() => Print.validate(Print.config({ ...integral, pin_clearance: 1.5 })), /wall/);
  assert.throws(() => Print.validate(Print.config({ ...integral, ribbon_width: 15 })), /outlets/);
  assert.throws(() => Print.validate(Print.config({ design: "frame", edge_length: 13 })), /openings/);
  assert.throws(() => Print.config({ design: "unknown" }), /design/);

  // Every design must remain a single continuous plate under each hinge option.
  const model = new Model(sample("principal_k9_minimum"));
  const placements = (ring, cfg) => Print.linkPlacements(
    ring.displayVertices().map((p) => p.map((v) => v * cfg.edge_length)), ring.binormals);
  const pose = placements(model, defaults);
  for (const hinge_type of ["pin", "cone", "integral"]) {
    const volumes = {};
    for (const design of Print.DESIGNS) {
      const cfg = Print.config({ hinge_type, design, torsion_angle: pose[0].alpha });
      const parts = builder.unit(cfg);
      try {
        assert.strictEqual(Boolean(parts.ring), design === "ring");
        // The two cylinders meeting at a powder outlet must not leave
        // coincident vertices after conversion to the STL's float32 format.
        const mesh = Print.meshArrays(parts.plate);
        const record = new DataView(Print.stl([{ ...mesh,
          matrix: Print.placementMatrix(pose[0], 1, cfg.zBottomHinge) }]));
        for (let offset = 84; offset < record.byteLength; offset += 50) {
          const p = (i) => record.getFloat32(offset + 12 + 4 * i, true);
          const ax = p(3) - p(0), ay = p(4) - p(1), az = p(5) - p(2);
          const bx = p(6) - p(0), by = p(7) - p(1), bz = p(8) - p(2);
          assert(Math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx) > 0,
            `Degenerate STL facet in ${design} with ${hinge_type} hinges`);
        }
        const shells = parts.plate.decompose();
        assert.strictEqual(shells.length, 1, `${design} with ${hinge_type} hinges must be connected`);
        shells.forEach((piece) => piece.delete());
        volumes[design] = parts.plate.volume();
        if (!cfg.inPlace) continue;
        const matrices = pose.map((p) => Print.placementMatrix(p, 1, cfg.zBottomHinge));
        const result = await Print.checkAssembly(parts, cfg, matrices);
        assert(result.ok, `K9 ${design} should clear at its starting pose`);
        const pair = await Print.checkAssembly(parts, cfg, Print.jointTestMatrices(cfg));
        assert(pair.ok, "the two-link sample must have a free hinge");
        close(result.closest.gap, cfg.pin_clearance, 1e-4, "gap through the complete hinge");
        // A shaft moved away from its socket is not a valid assembly even if no bodies intersect.
        matrices.at(-1)[12] += 1;
        await assert.rejects(Print.checkAssembly(parts, cfg, matrices), /misaligned/);
      } finally {
        Object.values(parts).forEach((part) => part.delete());
      }
    }
    assert(volumes.frame < volumes.diamond && volumes.diamond < volumes.plate);
  }

  // A wide K6 intersects itself, including across the closing hinge.
  const k6 = new Model(sample("classic_k6_right_angle"));
  const links = placements(k6, defaults);
  for (const width of [32, 25]) {
    const cfg = Print.config({ ...integral, ribbon_width: width, torsion_angle: links[0].alpha });
    const parts = builder.unit(cfg);
    try {
      const matrices = links.map((p) => Print.placementMatrix(p, 1, cfg.zBottomHinge));
      const result = await Print.checkAssembly(parts, cfg, matrices);
      assert.strictEqual(result.ok, width === 25);
      if (!result.ok) {
        assert.strictEqual(result.closest.gap, 0);
        assert.deepStrictEqual([result.closest.i, result.closest.j], [0, 5]);
      }
    } finally {
      parts.plate.delete();
    }
  }
}

function placementsOf(state, scale) {
  return Print.linkPlacements(state.points.map((p) => p.map((v) => v * scale)), state.binormals);
}

function checkPlacements(trace, cfg) {
  const placements = placementsOf(trace.states[123], cfg.edge_length);
  const n = placements.length;
  placements.forEach((placement) => {
    close(placement.length, cfg.edge_length, 1e-9, "edge length");
    close(placement.alpha, cfg.torsion_angle, 1e-9, "torsion");
  });
  // nextLinkMatrix reproduces the relative placement of neighbouring links;
  // the closing hinge of an anti-oriented ring differs by the link's 180°
  // symmetry about its axis.
  const angles = Print.foldAngles(placements, cfg.torsion_angle);
  const matrix = (p) => Print.placementMatrix(p, 1, cfg.zBottomHinge);
  const apply = (m, p) => Print.transformPoint(m, p);
  const probe = [[7.5, 1.2, 3.9], [-12, 0.4, 20], [3, -2, 30]];
  placements.forEach((placement, i) => {
    const next = placements[(i + 1) % n];
    const relative = Print.nextLinkMatrix(cfg, angles[i]);
    probe.forEach((point) => {
      const viaRelative = apply(matrix(placement), apply(relative, point));
      const flipped = [-point[0], -point[1], point[2]];
      const direct = [apply(matrix(next), point), apply(matrix(next), flipped)];
      const error = Math.min(...direct.map((q) => Math.hypot(
        q[0] - viaRelative[0], q[1] - viaRelative[1], q[2] - viaRelative[2],
      )));
      close(error, 0, 1e-8, `relative placement at hinge ${i}`);
    });
  });
}

async function clearance(builder, data, overrides) {
  const model = new Model(data);
  model.flowTime = 0.75;
  const trace = Print.traceCycle(model, 2);
  assert.ok(trace.periodic, "the flow returns to its start");
  assert.equal(trace.states[0].flowTime, 0.75);
  assert.ok(trace.states[1].flowTime > trace.states[0].flowTime);
  // Tracing in slices, as the studio does, gives the same poses.
  const sliced = new Model(data);
  sliced.flowTime = 0.75;
  const tracer = Print.cycleTracer(sliced, 2);
  let slices = 0;
  while (!tracer.run(-Infinity)) slices += 1;
  assert.equal(slices, trace.states.length - 1);
  assert.equal(tracer.periodic, true);
  assert.deepEqual(tracer.states.map((state) => state.flowTime), trace.states.map((state) => state.flowTime));
  assert.deepEqual(tracer.states.at(-1).points, trace.states.at(-1).points);
  // A caller may supply its own step, for instance along an exact orbit.
  const stepped = new Model(data);
  const own = Print.traceCycle(stepped, 2, {
    maxSteps: 5,
    advance: (ring) => ring.advanceFlow(1, 0.004),
  });
  assert.equal(own.states.length, 6);
  assert.equal(own.periodic, false);
  assert.ok(Math.abs(own.states[5].flowTime - 0.02) < 1e-15);
  const alpha = placementsOf(trace.states[0], 1)[0].alpha;
  const cfg = Print.config({ torsion_angle: alpha, ...overrides });
  const parts = builder.unit(cfg);
  const pin = builder.pin(cfg);
  const bodies = builder.linkBodies(parts, pin, cfg);
  const stride = Math.ceil(trace.states.length / 48);
  const poseIndices = trace.states.map((_, i) => i).filter(i => i % stride === 0);
  const poses = poseIndices.map(i => placementsOf(trace.states[i], cfg.edge_length)
    .map(p => Print.placementMatrix(p, 1, cfg.zBottomHinge)));
  const angles = trace.states.flatMap((state) => Print.foldAngles(placementsOf(state, 1), alpha));
  try {
    const result = await Print.linkGaps(bodies, cfg, { poses, poseIndices, angles });
    const { stateIndex, i, j, gap } = result.closest;
    model.restore(trace.states[stateIndex].state);
    const displayed = Print.linkPlacements(
      model.displayVertices().map(point => point.map(x => x * cfg.edge_length)), model.binormals,
    );
    const matrix = link => Print.placementMatrix(displayed[link], 1, cfg.zBottomHinge);
    const adjacent = (i + 1) % model.n === j;
    const left = (adjacent ? bodies.top : bodies.all).transform(matrix(i));
    const right = (adjacent ? bodies.bottom : bodies.all).transform(matrix(j));
    try {
      close(left.minGap(right, result.searchLength), gap, 2e-5, "gap at the restored pose and links");
    } finally {
      left.delete(); right.delete();
    }
    return { trace, cfg, ...result };
  } finally {
    bodies.delete();
    parts.plate.delete();
    pin.delete();
  }
}

async function checkClearance(builder) {
  // Python: principal K7, 43 mm: non-adjacent 0.66 mm, adjacent > 3 mm.
  const principal = await clearance(builder, sample("principal_k7_minimum"), {});
  checkPlacements(principal.trace, principal.cfg);
  close(principal.nonAdjacent.gap, 0.66, 0.02, "principal K7 non-adjacent gap");
  assert.ok(principal.adjacent.gap >= 3, "principal K7 adjacent links stay apart");
  assert.strictEqual(principal.nonAdjacentContacts.length, 0);
  assert.strictEqual(principal.adjacentContactAngles.length, 0);
  // Python: mirror principal K7 (Möbius sample), 36 mm: the seven adjacent
  // pairs touch away from their hinge; non-adjacent links stay > 3 mm apart.
  const mirror = await clearance(builder, sample("mobius_k7_oriented"), { ribbon_width: 36 });
  assert.ok(mirror.adjacentContactAngles.length > 0, "mirror K7 adjacent contact");
  assert.ok(mirror.adjacent.gap < 0.4);
  assert.ok(mirror.nonAdjacent.gap >= 3);
}

async function checkAdjustableClearance(builder) {
  // Four 1 mm cubes give the two non-neighbour pairs gaps of 4 and 6 mm.
  const cube = builder.Manifold.cube([1, 1, 1]);
  const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const poses = [[0, 10, 5, 17].map((x) => Print.affine(identity, [x, 0, 0]))];
  try {
    const result = await Print.linkGaps({ all: cube }, Print.config(), {
      poses, poseIndices: [13], angles: [], limit: 5,
    });
    close(result.nonAdjacent.gap, 4, 1e-6, "closest gap beyond 3 mm");
    assert.equal(result.closest.stateIndex, 13);
    assert.deepEqual([result.closest.i, result.closest.j], [0, 2]);
    assert.deepStrictEqual(result.nonAdjacentContacts.map(({ i, j }) => [i, j]), [[0, 2]]);
  } finally {
    cube.delete();
  }

  // These tips meet at a fold of 0, between sampled poses. The closest actual
  // fold is the closing hinge of pose 1 at −0.008 rad, with a measurable gap.
  const cfg = Print.config();
  const tip = builder.Manifold.cube([0.02, 0.02, 0.02], true);
  const top = tip.translate([0, 0, cfg.zTopHinge + 20]);
  const bottom = tip.translate([0, 0, cfg.zBottomHinge + 20]);
  try {
    const result = await Print.linkGaps({ all: tip, top, bottom }, cfg, {
      poses: [[0, 1, 2].map(x => Print.affine(identity, [x, 0, 0]))],
      angles: [0.10, -0.11, 0.09, -0.014, 0.010, -0.008], limit: 0.05,
    });
    assert.equal(result.adjacentContactAngles.length, 0);
    const { stateIndex, i, j, theta, gap } = result.closest;
    assert.deepEqual([stateIndex, i, j, theta], [1, 2, 0, -0.008]);
    assert.ok(gap > 0.1 && gap < 0.16);
  } finally {
    tip.delete(); top.delete(); bottom.delete();
  }

  for (const hingeType of ["pin", "cone"]) {
    const cfg = Print.config({ hinge_type: hingeType, with_ring: true, ring_gap: 0.8 });
    const parts = builder.unit(cfg);
    const pin = cfg.usesPins ? builder.pin(cfg) : null;
    const bodies = builder.linkBodies(parts, pin, cfg);
    try {
      close(parts.ring.boundingBox().min[2], cfg.zPlateBottom + cfg.slit_rail_height + 0.8,
        1e-6, hingeType + " captive ring gap");
      close(bodies.all.volume(), parts.plate.volume() + parts.ring.volume() + (pin?.volume() || 0),
        1e-5, hingeType + " clearance check includes every part");
    } finally {
      bodies.delete();
      pin?.delete();
      parts.ring.delete();
      parts.plate.delete();
    }
  }
}

function inflate(archive) {
  const entries = {};
  let offset = 0;
  while (archive.readUInt32LE(offset) === 0x04034b50) {
    const method = archive.readUInt16LE(offset + 8);
    const crc = archive.readUInt32LE(offset + 14);
    const size = archive.readUInt32LE(offset + 18);
    const nameLength = archive.readUInt16LE(offset + 26);
    const name = archive.subarray(offset + 30, offset + 30 + nameLength).toString();
    const body = archive.subarray(offset + 30 + nameLength, offset + 30 + nameLength + size);
    const data = method === 8 ? zlib.inflateRawSync(body) : body;
    assert.strictEqual(Print.crc32(data), crc, `${name} CRC`);
    entries[name] = data.toString();
    offset += 30 + nameLength + size;
  }
  return entries;
}

async function checkFdm(builder) {
  require("./families.js");
  require("./fdm.js");
  require("./fdm-pose.js");
  require("./fdm-trials.js");
  const Fdm = globalThis.KaleidocycleFdm, Pose = globalThis.KaleidocycleFdmPose;
  const { criticalCircle } = globalThis.KaleidocycleFamilies;
  assert.throws(() => Fdm.config(28), /edge length/);
  assert.throws(() => Fdm.config(32, NaN), /gap/);
  assert.throws(() => Fdm.inspect({ positions: [0, 0, 1, 0, 1, 1, 1, 0, 1], indices: [0, 1, 2] }),
    /overhangs/);
  for (const [n, edge, gap, phase] of [[6, 32, 0.4, 0], [6, 29, 0.55, 0.25],
    [8, 60, 0.25, 0.5], [10, 32, 0.4, 0.75], [12, 32, 0.4, 0]]) {
    const cfg = Fdm.config(edge, gap), parts = Fdm.build(builder, cfg);
    try {
      const circle = criticalCircle(n, n / 2);
      const meshes = {};
      for (const [key, part] of Object.entries(parts)) {
        const mesh = Print.meshArrays(part);
        const { base, overhang } = Fdm.inspect(mesh);
        assert.ok(base > 240 && overhang < 45.01);
        meshes[key] = mesh;
      }
      const plan = Pose.plan(circle, phase + 0.01, cfg, meshes);
      close(plan.phase, phase, 1e-10, "nearest print phase");
      close(plan.size[2], 10.8, 1e-5, "FDM height");
      const check = Fdm.check(parts, plan, gap);
      assert.ok(check.ok);
      close(check.gap, gap, 0.002, "actual hinge gap");
      for (const turn of [0.063, 0.125, 0.25, 0.41, 0.75]) {
        const model = new Model({ n, hinges: circle.binormals(phase + turn) });
        const display = { points: model.displayVertices(), binormals: model.binormals };
        const matrices = Pose.placements(display, cfg, plan.parity, plan.up, 1);
        assert.ok(Fdm.check(parts, { matrices, parity: plan.parity }, gap).ok);
      }
      const trial = globalThis.KaleidocycleFdmTrials.prepare(builder, cfg, parts, plan);
      assert.equal(trial.placements.length, 4);
      assert.ok(trial.size[0] < 80 && trial.size[1] < 40);
      if (n !== 6 || edge !== 32) continue;
      close(plan.angle, 15, 1e-4, "triangle bed yaw");
      close(plan.size[0], 74.42, 0.01, "triangle footprint");
      const bad = plan.matrices.slice();
      bad[2] = bad[0];
      assert.ok(!Fdm.check(parts, { ...plan, matrices: bad }, gap).ok);
      for (const layout of [trial, { meshes, placements: Fdm.placements(plan) }]) {
        const bytes = await Print.placed3MF({ title: "FDM", ...layout, centre: [90, 90] });
        const xml = inflate(Buffer.from(bytes))["3D/3dmodel.model"];
        assert.equal(xml.match(/<mesh>/g).length, 1);
        assert.equal(xml.match(/<item /g).length, 1);
        assert.ok(xml.includes("90.000000 90.000000 0"));
        const triangles = layout.placements.reduce((sum, { key }) => sum + layout.meshes[key].indices.length / 3, 0);
        assert.equal(xml.match(/<triangle /g).length, triangles);
      }
    } finally {
      Object.values(parts).forEach(part => part.delete());
    }
  }
}

async function checkSpatialFdm(builder) {
  require("./fdm-search.js");
  require("./fdm-adaptive.js");
  require("./fdm-compact.js");
  require("./fdm-planner.js");
  const Fdm = globalThis.KaleidocycleFdm, Planner = globalThis.KaleidocycleFdmPlanner;
  const Adaptive = globalThis.KaleidocycleAdaptive;
  const { criticalCircle } = globalThis.KaleidocycleFamilies;
  const cfg = Fdm.config(56, 0.4);
  await assert.rejects(Planner.plan(builder, criticalCircle(44, 3), 0.216, cfg, () => {}),
    /No suitable hinge inclinations/);
  for (const [n, winding] of [[7, 3], [8, 3], [9, 3], [12, 4]]) {
    const circle = criticalCircle(n, winding);
    const result = await Planner.plan(builder, circle, 0, cfg, () => {});
    const { parts, plan } = result;
    try {
      assert.equal(parts.length, n);
      assert.ok(!circle.rightAngle);
      assert.ok(Adaptive.engagement(plan.state.candidate, cfg.clearance) > 0.2);
      assert.ok(plan.size.every(v => v > 0 && v < 256));
      close(result.gap, 0.4, 0.002, "inclined joint gap");
      const trial = Planner.trial(result);
      assert.equal(trial.placements.length, 3);
      const archive = await Print.placed3MF({ title: "Trial", ...trial });
      const xml = inflate(Buffer.from(archive))["3D/3dmodel.model"];
      assert.equal(xml.match(/<triangle /g).length,
        trial.placements.reduce((sum, { key }) => sum + result.meshes[key].indices.length / 3, 0));
      // Every link must carry both original axes rigidly through the
      // motion. In particular the signed seam of odd rings must coincide.
      const model = new Model({ n, hinges: circle.binormals(0.318) });
      const display = { points: model.displayVertices(), binormals: model.binormals };
      const frames = Adaptive.matrices(plan.state, display, 1 / cfg.edge_length);
      frames.forEach((matrix, i) => {
        for (const j of [i, i + 1]) {
          const point = plan.state.p[j];
          const axis = plan.state.candidate.binormals[j];
          const p = Print.transformPoint(matrix, point);
          const b = Print.transformPoint(matrix, point.map((v, k) => v + axis[k] * cfg.edge_length));
          for (let k = 0; k < 3; ++k) {
            close(p[k], display.points[j][k], 1e-7, "hinge point");
            close(b[k] - p[k], display.binormals[j][k], 1e-7, "hinge direction");
          }
        }
      });
    } finally { parts.forEach(s => s.delete()); }
  }
}

async function checkRibbon(builder) {
  const Fdm = globalThis.KaleidocycleFdm, Planner = globalThis.KaleidocycleFdmPlanner;
  const Compact = globalThis.KaleidocycleCompact, Adaptive = globalThis.KaleidocycleAdaptive;
  const cfg = { ...Fdm.config(34, Compact.defaultClearance), compact: true };
  assert.equal(cfg.clearance, 0.35);
  assert.equal(Compact.width.default, 20);
  for (const ribbon_width of [14.9, 60.1, NaN]) {
    assert.throws(() => Compact.layout({ angles: [0] }, { ...cfg, ribbon_width }), /hinge length/);
  }
  // A poorly inclined pin or a tip which can slip free must be rejected
  // before any mesh is created.
  assert.equal(Compact.layout({ angles: [45] }, cfg), null);
  assert.equal(Compact.layout({ angles: [35] }, { ...cfg, clearance: 0.55 }), null);
  const inclined = { angles: [57.5], binormals: [[0, 0, 1], [0, 0, 1]], points: [[0, 0, 0]], spread: 1 };
  assert.equal(Compact.layout(inclined, { ...cfg, ribbon_width: 15 }), null);
  assert.ok(Compact.layout(inclined, cfg).hinges[0].steep);

  // Isolate the upright joint at the origin. At each end the shaft must
  // reach the strip continuously, with an open side under the sleeve.
  const upright = Compact.layout({
    angles: [0, 90, 0], binormals: [[0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0]],
    points: [[-1, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0]], spread: 0,
  }, cfg);
  const shaft = Compact.link(builder, upright, 1, true, false);
  const collar = Compact.link(builder, upright, 0, true, false);
  try {
    for (const z of [1.3 - upright.half, upright.half - 1.3]) {
      assert.equal(shaft.rayCast([0, 0, z], [7, 0, z]).length, 0, "unbroken spindle arm");
    }
    const { bottom, top } = upright.hinges[1];
    for (const z of [1.3 - upright.half, bottom, (bottom + top) / 2, top]) {
      const hits = shaft.rayCast([0, 0, z], [-7, 0, z]);
      assert.equal(hits.length, 1);
      close(hits[0].position[0], -3.06, 1e-5, "full spindle radius, no lower flange");
    }
    for (const angle of [-85, 0, 85]) {
      const turned = collar.rotate([0, 0, angle]);
      try { close(shaft.minGap(turned, 1), cfg.clearance, 0.002, "arm clearance"); }
      finally { turned.delete(); }
    }
    // Bound the lateral play of the centred, upright joint at the default fit.
    for (const angle of [-3.3, -3, 3, 3.3]) {
      const tilted = collar.rotate([angle, 0, 0]);
      const contact = shaft.intersect(tilted);
      try { assert.equal(contact.isEmpty(), Math.abs(angle) === 3, "centred spindle tilt"); }
      finally { contact.delete(); tilted.delete(); }
    }
    // The lower arm stops the sleeve just beyond the specified axial gap.
    const shifted = collar.translate([0, 0, -cfg.clearance - 0.05]);
    const stop = shaft.intersect(shifted);
    try { assert.ok(stop.volume() > 0.01, "lower spindle stop"); }
    finally { stop.delete(); shifted.delete(); }
  } finally { shaft.delete(); collar.delete(); }

  // Isolate one straight joint with the axis along Y. Rocking about Z
  // should be limited by the opposed cones before the strip hits the drum.
  const wide = Compact.layout({
    angles: [0, 0, 0], binormals: Array.from({ length: 4 }, () => [0, 1, 0]),
    points: [[-1, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0]], spread: 0,
  }, { ...cfg, ribbon_width: 60 });
  const fork = Compact.link(builder, wide, 0, false, true);
  const sleeve = Compact.link(builder, wide, 1, false, true);
  const tilted = sleeve.rotate([0, 0, 1.35]);
  const contact = fork.intersect(tilted);
  try {
    close(fork.minGap(sleeve, 0.5), cfg.clearance, 0.002, "straight hinge gap");
    assert.ok(!contact.isEmpty());
    const { min, max } = contact.boundingBox();
    assert.ok(min[0] > -4 && max[0] < 4 && min[1] < -25 && max[1] > 25, "both cone seats limit rocking");
  } finally { [contact, tilted, sleeve, fork].forEach(s => s.delete()); }

  for (const [n, clearance, ribbon_width] of [
    [7, Compact.defaultClearance], [9, Compact.defaultClearance],
    [6, 0.40, 16.8], [7, 0.40, 16.8], [9, 0.40, 16.8], [7, 0.35, 16.8], [7, 0.45, 16.8],
    [6, 0.40, 15], [6, 0.40, 24], [12, 0.40, 20], [7, 0.55, 15], [9, 0.55, 60],
  ]) {
    const cfg = { ...Fdm.config(34, clearance), compact: true, ribbon_width };
    const circle = globalThis.KaleidocycleFamilies.criticalCircle(n, 3);
    const result = await Planner.plan(builder, circle, 0, cfg, () => {});
    const { parts, meshes, plan } = result;
    try {
      assert.equal(parts.length, n);
      assert.ok(parts.every(p => p.status() === "NoError" && p.volume() > 0));
      const { state } = plan;
      assert.equal(new Set(state.hinges.map(h => h.steep)).size, 2);
      // Both the closed fork and the annular sleeve have a through hole.
      // This checks both arms at every steep axis, including the seam.
      parts.forEach((part, i) => {
        const ends = [state.hinges[i], state.hinges[(i + 1) % n]];
        assert.equal(part.genus(), ends.filter(h => h.steep).length, "captured upright bearing");
      });
      if (ribbon_width === undefined) {
        assert.ok(plan.size[2] < 37 && Math.max(...plan.size) < 108);
      } else if (ribbon_width === 16.8) {
        assert.ok(plan.size[2] < 36 && Math.max(...plan.size) < (n === 7 ? 80 : 108));
      }
      assert.ok(state.hinges.every(h => 2 * h.half === (ribbon_width ?? Compact.width.default)));
      for (const h of state.hinges.filter(h => !h.steep)) {
        close(h.socket, Math.max(4.5, h.half - 3.9), 1e-8, "shallow socket span");
      }
      close(Math.hypot(...state.p[1].map((x, i) => x - state.p[0][i])), 34, 1e-6, "fixed edge");
      const placed = Fdm.placements(plan).map(({ key, matrix }) => ({ ...meshes[key], matrix }));
      const { lo, hi } = Print.bounds(placed);
      close(lo[2], 0, 1e-5, "ribbon on bed");
      close(state.dz, plan.matrices[0][14], 1e-6, "bed preview offset");
      plan.size.forEach((x, i) => close(hi[i] - lo[i], x, 1e-4, "ribbon bounds"));
      if (n === 6) {
        close(plan.size[2], (ribbon_width ?? Compact.width.default) - 0.3, 1e-5, "planed first layer");
        for (const m of placed) close(Print.bounds([m]).lo[2], 0, 1e-5, "upright hinge on bed");
      } else {
        assert.ok(placed.some(m => Print.bounds([m]).lo[2] > 1), "no permanent feet");
      }
      close(result.gap, cfg.clearance, 0.002, "ribbon gap");
      if (n === 12) {
        assert.equal(Print.plateFit(plan.size, 141), "wide");
        assert.equal(Print.plateFit(plan.size, 142), "fits");
      }
      const model = new Model({ n, hinges: circle.binormals(0.317) });
      const matrices = Adaptive.matrices(state, { points: model.displayVertices(), binormals: model.binormals });
      assert.ok(Fdm.check(parts, { state, matrices }, cfg.clearance).ok);
      const trial = Planner.trial(result);
      assert.equal(trial.placements.length, 3);
      const keys = trial.placements.map(p => p.key);
      assert.deepEqual(keys, [keys[0], (keys[0] + 1) % n, (keys[0] + 2) % n]);
      const xml = inflate(Buffer.from(await Print.placed3MF({ title: "Ribbon", ...trial })))["3D/3dmodel.model"];
      assert.equal(xml.match(/<triangle /g).length, keys.reduce((s, k) => s + meshes[k].indices.length / 3, 0));
    } finally { parts.forEach(p => p.delete()); }
  }
}

async function checkFdmDecorations(builder) {
  const Fdm = globalThis.KaleidocycleFdm, Planner = globalThis.KaleidocycleFdmPlanner;
  const Compact = globalThis.KaleidocycleCompact;
  const circle = globalThis.KaleidocycleFamilies.criticalCircle(9, 3, 1);
  const candidates = globalThis.KaleidocycleFdmSearch.candidates(circle, 0);
  for (const [edge, ribbon_width] of [[29, 15], [29, 60], [34, 16.8], [34, 30], [60, 15], [60, 60]]) {
    const cfg = { ...Fdm.config(edge), compact: true, ribbon_width };
    const pose = candidates.find(c => Compact.layout(c, cfg));
    const build = design => Compact.link(builder, Compact.layout(pose, { ...cfg, design }), 0, false, true);
    const plain = build("ribbon");
    const genus = plain.genus();
    plain.delete();
    for (const [design, holes] of [["diamond", 3], ["frame", 1], ["ring", 2]]) {
      const part = build(design);
      const pieces = part.decompose().sort((a, b) => b.volume() - a.volume());
      try {
        assert.equal(pieces.length, design === "ring" ? 2 : 1);
        const [body, loop] = pieces;
        assert.equal(body.genus(), genus + holes, design + " openings");
        if (!loop) continue;
        assert.equal(loop.genus(), 1);
        const axis = pose.points[1].map((x, k) => x - pose.points[0][k]);
        const mid = pose.points[1].map((x, k) => (x + pose.points[0][k]) * edge / 2);
        const { positions } = Print.meshArrays(loop);
        let outer = 0, inner = Infinity;
        for (let i = 0; i < positions.length; i += 3) {
          const v = mid.map((x, k) => positions[i + k] - x);
          const along = v.reduce((s, x, k) => s + x * axis[k], 0);
          const r = Math.hypot(...v.map((x, k) => x - along * axis[k]));
          outer = Math.max(outer, r);
          inner = Math.min(inner, r);
        }
        assert.ok(outer <= 6.0001 && inner <= 3.8401, "unsupported ring crown");
        if (ribbon_width === 16.8) close(outer, 4.704, 0.0001, "sliced ring radius");
        const stop = Math.min(7.5, (edge - 11.6) / 4);
        const travel = stop - (outer - inner) / 2;
        for (const distance of [-stop, -travel, -2, 0, 2, travel, stop]) {
          const moved = loop.translate(axis.map(x => distance * x));
          try {
            const expected = Math.abs(distance) >= travel ? 0 : 0.70;
            close(body.minGap(moved, 1), expected, 0.002, "captive ring slide and stops");
          } finally { moved.delete(); }
        }
      } finally { pieces.forEach(s => s.delete()); part.delete(); }
    }
  }

  const cfg = { ...Fdm.config(34), compact: true, ribbon_width: 16.8, design: "ring" };
  const result = await Planner.plan(builder, circle, 0, cfg, () => {});
  try {
    assert.equal(result.checkedPoses, Planner.samples);
    assert.ok(result.ringSupport.every(risk => risk === 0));
    close(result.gap, cfg.clearance, 0.002, "hinge clearance with rings");
    const trial = Planner.trial(result);
    assert.equal(trial.placements.length, 3);
    const xml = inflate(Buffer.from(await Print.placed3MF({ title: "Rings", ...trial })))["3D/3dmodel.model"];
    const triangles = trial.placements.reduce((n, { key }) => n + result.parts[key].numTri(), 0);
    assert.equal(xml.match(/<triangle /g).length, triangles);
  } finally { result.parts.forEach(p => p.delete()); }

  for (const [n, edge, ribbon_width, design, winding = 3] of [
    [6, 29, 23, "ring"], [12, 34, 16.8, "ring"], [9, 34, 16.8, "ring", 6],
    [12, 34, 16.8, "diamond"], [12, 34, 16.8, "frame"],
  ]) {
    const model = globalThis.KaleidocycleFamilies.criticalCircle(n, winding, 1);
    const options = { ...cfg, design, edge_length: edge, ribbon_width };
    const build = await Planner.plan(builder, model, 0, options, () => {});
    const { parts, plan, gap, checkedPoses, ringSupport } = build;
    try {
      assert.equal(checkedPoses, Planner.samples);
      close(gap, cfg.clearance, 0.002, design + " cycle clearance");
      if (design !== "ring") continue;
      if (n === 12 || winding === 6) {
        assert.ok(ringSupport.includes(1), "limited vertical access to an ornament");
        assert.ok(Planner.trial(build).placements.some(p => ringSupport[p.key] === 1));
      }
      // At K6 E29 H23 the original rings overlapped by 0.18 mm³ when
      // pushed towards their common hinge, despite clearing at the centre.
      const sweeps = parts.map((_, i) => Compact.ringSweep(builder, plan.state, i));
      try {
        assert.ok(sweeps[0].minGap(sweeps[n - 1], 1) >= cfg.clearance);
        // A collision involving a swept volume reports the owning link.
        const blocked = [...sweeps];
        blocked[n - 1] = sweeps[0];
        const check = Fdm.check(parts, plan, cfg.clearance, blocked);
        assert.equal(check.ok, false);
        assert.deepEqual(check.pair, [0, n - 1]);
        assert.deepEqual(check.adjustable, []);
      } finally { sweeps.forEach(s => s.delete()); }
    } finally { parts.forEach(p => p.delete()); }
  }
  const edited = await Planner.planPose(builder, new Model(sample("generic_k8_nonoriented")), cfg, () => {});
  try {
    assert.equal(edited.checkedPoses, 1);
    assert.equal(edited.ringSupport.length, 8);
    close(edited.gap, cfg.clearance, 0.002, "single pose with sliding rings");
  } finally { edited.parts.forEach(p => p.delete()); }
}

async function checkCurrentModel(builder) {
  const Fdm = globalThis.KaleidocycleFdm, Planner = globalThis.KaleidocycleFdmPlanner;
  const { criticalCircle } = globalThis.KaleidocycleFamilies;
  const cfg = { ...Fdm.config(34), compact: true, ribbon_width: 16.8 };
  // The first sixteen directions ranked by height cannot fit these short
  // spindles. Apply the bearing test before capping the search.
  const k12 = new Model({ n: 12, hinges: criticalCircle(12, 3, 1).binormals(0) });
  const short = await Planner.planPose(builder, k12, { ...cfg, ribbon_width: 15 }, () => {});
  try {
    assert.equal(short.checkedPoses, 1);
    close(short.gap, cfg.clearance, 0.002, "short inclined hinge gap");
  } finally { short.parts.forEach(p => p.delete()); }
  // A general ring has no phase parameter. Its exact N+1 signed axes
  // must survive a rigid change of build direction, including the seam.
  for (const name of ["generic_k8_nonoriented", "generic_k9_oriented", "explicit_k15_knotted"]) {
    const model = new Model(sample(name));
    const before = model.snapshot();
    const { plan, parts, gap, checkedPoses } = await Planner.planPose(builder, model, cfg, () => {});
    try {
      assert.equal(plan.phase, null);
      assert.equal(checkedPoses, 1);
      assert.deepEqual(model.snapshot(), before);
      assert.equal(parts.length, model.n);
      close(gap, cfg.clearance, 0.002, "current pose clearance");
      const display = { points: model.displayVertices(), binormals: model.binormals };
      const frames = globalThis.KaleidocycleAdaptive.matrices(plan.state, display, 1 / cfg.edge_length);
      frames.forEach((matrix, i) => {
        for (const j of [i, i + 1]) {
          const origin = plan.state.p[j], axis = plan.state.candidate.binormals[j];
          const point = Print.transformPoint(matrix, origin);
          const end = Print.transformPoint(matrix, origin.map((v, k) => v + cfg.edge_length * axis[k]));
          for (let k = 0; k < 3; k++) {
            close(point[k], display.points[j][k], 1e-7, "pose vertex");
            close(end[k] - point[k], display.binormals[j][k], 1e-7, "pose axis");
          }
        }
      });
    } finally { parts.forEach(p => p.delete()); }
  }
  const open = new Model(sample("generic_k8_nonoriented"));
  open.curvatures[0] += 0.1;
  open.update();
  await assert.rejects(Planner.planPose(builder, open, cfg, () => {}), /not closed/);
  await assert.rejects(Planner.plan(builder, criticalCircle(24, 6, 2), 0, cfg, () => {}), /repeats/);
  await assert.rejects(Planner.plan(builder, criticalCircle(18, 3, 1), 0,
    { ...cfg, ribbon_width: 15 }, () => {}), /Increase Hinge length/);
  for (const [n, m, j, edge] of [[18, 3, 1, 34], [20, 5, 2, 34], [24, 6, 1, 29]]) {
    const { plan, parts, gap, checkedPoses } = await Planner.plan(builder, criticalCircle(n, m, j),
      0, { ...cfg, edge_length: edge }, () => {});
    try {
      assert.equal(checkedPoses, 24);
      assert.equal(parts.length, n);
      assert.ok(plan.size.every(x => x < 256));
      close(gap, cfg.clearance, 0.002, "large ring gap");
    } finally { parts.forEach(p => p.delete()); }
  }
}

async function checkFiles(builder) {
  const cfg = Print.config({ torsion_angle: K7 });
  const plate = builder.unit(cfg).plate;
  const pin = builder.pin(cfg);
  const plateMesh = Print.meshArrays(plate);
  const pinMesh = Print.meshArrays(pin);

  // Binary STL: header, triangle count and record size.
  const stl = Buffer.from(Print.stl([plateMesh, { ...pinMesh, matrix: Print.affine([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 5]) }]));
  const triangles = (plateMesh.indices.length + pinMesh.indices.length) / 3;
  assert.strictEqual(stl.readUInt32LE(80), triangles);
  assert.strictEqual(stl.length, 84 + 50 * triangles);

  // Plate layout as cad._plate_layout (7 units 43.06 × 41.81 mm, 7 pins).
  const layout = Print.plateLayout(7, 43.06, 41.81, { pinCount: 7, pinLength: 43, pinWidth: 3.7 });
  const units = [[78.94, 80.19], [128, 80.19], [177.06, 80.19], [78.94, 128], [128, 128], [177.06, 128], [78.94, 175.81]];
  const pins = [[128, 161.26], [128, 170.96], [128, 180.66], [128, 190.36], [177.06, 166.11], [177.06, 175.81], [177.06, 185.51]];
  layout.units.forEach((p, i) => p.forEach((v, k) => close(v, units[i][k], 1e-9, "unit position")));
  layout.pins.forEach((p, i) => p.forEach((v, k) => close(v, pins[i][k], 1e-9, "pin position")));

  // 3MF: one object per distinct part, one build item per unit and pin, and
  // every mesh closed (each edge shared by two triangles in opposite order).
  const archive = Buffer.from(await Print.threeMF({
    title: "test",
    objects: [
      { key: "unit", name: "twisted_plate", parts: [{ name: "plate", mesh: plateMesh }] },
      { key: "pin", name: "hinge_pin", parts: [{ name: "pin", mesh: pinMesh }] },
    ],
    items: [
      ...layout.units.map(([x, y]) => ({ key: "unit", x, y })),
      ...layout.pins.map(([x, y]) => ({ key: "pin", x, y })),
    ],
  }));
  const entries = inflate(archive);
  assert.deepStrictEqual(Object.keys(entries), ["[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"]);
  const model = entries["3D/3dmodel.model"];
  assert.ok(model.includes('<metadata name="Application">kaleidocycle</metadata>'));
  assert.strictEqual((model.match(/<object /g) || []).length, 2);
  assert.strictEqual((model.match(/<item /g) || []).length, 14);
  for (const object of model.split("<object ").slice(1)) {
    const zs = [...object.matchAll(/z="([-\d.]+)"/g)].map((m) => Number(m[1]));
    close(Math.min(...zs), 0, 1e-6, "object rests on the bed");
    const edges = new Map();
    for (const [, a, b, c] of object.matchAll(/v1="(\d+)" v2="(\d+)" v3="(\d+)"/g)) {
      [[a, b], [b, c], [c, a]].forEach(([u, v]) => {
        const key = `${u}>${v}`;
        assert.ok(!edges.has(key), "consistently oriented triangles");
        edges.set(key, true);
      });
    }
    for (const key of edges.keys()) {
      const [u, v] = key.split(">");
      assert.ok(edges.has(`${v}>${u}`), "closed mesh");
    }
  }
  plate.delete();
  pin.delete();
}

(async () => {
  const wasm = await globalThis.KaleidocycleManifold.load();
  const builder = Print.createBuilder(wasm);
  checkConfig();
  await checkAssembly3MF(false);
  await checkAssembly3MF(true);
  checkParts(builder);
  await checkStudioDesigns(builder);
  await checkFiles(builder);
  await checkFdm(builder);
  await checkSpatialFdm(builder);
  await checkRibbon(builder);
  await checkFdmDecorations(builder);
  await checkCurrentModel(builder);
  await checkClearance(builder);
  await checkAdjustableClearance(builder);
  console.log("web/printmodel.js: all print-model checks passed");
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
