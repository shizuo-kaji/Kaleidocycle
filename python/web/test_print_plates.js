/* Separate link and pin sets centred on one or more 256 mm beds. */
"use strict";

const assert = require("node:assert/strict");
const Print = require("./printmodel.js");

// Fit uses the true mesh extents, before rounding to the displayed 0.1 mm.
assert.equal(Print.plateFit([256, 255, 256], 256, 256), "fits");
assert.equal(Print.plateFit([256.001, 240, 12], 256, 256), "wide");
assert.equal(Print.plateFit([200, 256.001, 12], 256, 256), "wide");
assert.equal(Print.plateFit([240, 250, 256.001], 256, 256), "tall");
assert.equal(Print.plateFit([105, 110, 300], 120), "fits");
assert.equal(Print.plateFit([105, 110, 300], NaN), "invalid");
assert.equal(Print.plateFit(undefined, 256, 256), "unknown");
assert.equal(Print.plateFit([105, 110, NaN], 256, 256), "unknown");

function checkPlates(n, width, depth, pinLength = 0, pinWidth = 0) {
  const plates = Print.partPlates(n, width, depth, pinLength, pinWidth);
  assert.equal(plates.reduce((count, plate) => count + plate.units.length, 0), n);
  const sizes = plates.map(plate => plate.units.length);
  assert.ok(Math.max(...sizes) - Math.min(...sizes) <= 1);
  for (const { units, pins } of plates) {
    assert.ok(units.length > 0);
    assert.equal(pins.length, pinLength ? units.length : 0);
    const items = [
      ...units.map(([x, y]) => [x, y, width, depth]),
      ...pins.map(([x, y]) => [x, y, pinLength, pinWidth]),
    ];
    const tolerance = 1e-7;
    for (const [i, [x, y, w, d]] of items.entries()) {
      assert.ok(x - w / 2 >= 3 - tolerance && x + w / 2 <= 253 + tolerance);
      assert.ok(y - d / 2 >= 3 - tolerance && y + d / 2 <= 253 + tolerance);
      for (const [cx, cy, cw, cd] of items.slice(0, i)) {
        assert.ok(Math.abs(cx - x) >= (cw + w) / 2 + 6 - tolerance ||
          Math.abs(cy - y) >= (cd + d) / 2 + 6 - tolerance);
      }
    }
  }
  return plates;
}

const original = Print.plateLayout(7, 43.06, 41.81, { pinCount: 7, pinLength: 43, pinWidth: 3.7 });
assert.deepEqual(checkPlates(7, 43.06, 41.81, 43, 3.7), [original]);
assert.equal(checkPlates(48, 43.06, 41.81, 43, 3.7).length, 3);
assert.equal(checkPlates(48, 43.06, 41.81).length, 2);
// At the smaller torsion of the principal K48 the links are much narrower.
assert.equal(checkPlates(48, 43.07, 11.17, 43, 3.7).length, 2);
assert.equal(checkPlates(48, 43.07, 10.19).length, 1);
checkPlates(61, 46.4, 14.5, 53.2, 3.7);
checkPlates(57, 30, 72);
checkPlates(13, 150, 150, 150, 4);
assert.deepEqual(Print.partPlates(7, 260, 30), []);
console.log("Separate part counts, plate margins and spacing passed.");
