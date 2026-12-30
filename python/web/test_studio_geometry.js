/* Real pointer and keyboard events through Chromium, including touch pinch. */
'use strict';
const assert = require('node:assert/strict');
const {browserTest} = require('./test_studio_history.js');

browserTest(async (browser, url) => {
  const errors = [];
  async function load(width, height, hasTouch = false) {
    const page = await browser.newPage({viewport: {width, height}, hasTouch});
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(url);
    await page.waitForFunction(() => window.KaleidocycleStudio?.lastDisplay);
    await page.evaluate(() => { window.studio = window.KaleidocycleStudio; });
    return page;
  }
  let page = await load(1366, 820);
  const pose = () => page.evaluate(() => [...studio.model.curvatures, studio.model.flowTime, studio.poseEdit]);
  const selected = () => page.evaluate(() => studio.selectedVertex);
  const distance = () => page.evaluate(() => studio.cameraState.distance);
  const vertex = i => page.evaluate(index => {
    const r = studio.renderer.domElement.getBoundingClientRect();
    const p = studio.threeVector(studio.lastDisplay.points[index]).project(studio.camera);
    return [r.left + (1 + p.x) * r.width / 2, r.top + (1 - p.y) * r.height / 2];
  }, i);
  const diagram = (x, y) => page.evaluate(([u, v]) => {
    const plot = document.getElementById('configurationPlot');
    const p = new DOMPoint(u, v).matrixTransform(plot.getScreenCTM());
    return [p.x, p.y];
  }, [x, y]);
  const render = () => page.evaluate(() => new Promise(resolve =>
    requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
  await render();

  const initial = await pose();
  await page.mouse.click(...await vertex(4));
  assert.equal(await selected(), 4);
  assert.deepEqual(await pose(), initial);
  await page.click('#analysisTab');
  const plot = page.locator('#analysisCanvas');
  assert.match(await plot.getAttribute('aria-label'), /^n = 4/);
  const bounds = await plot.boundingBox();
  await page.mouse.click(bounds.x + 30 + (bounds.width - 38) * 2.5 / 9, bounds.y + 50);
  assert.equal(await selected(), 2);
  await plot.press('End');
  assert.equal(await selected(), 8);
  await page.click('#analysisPortrait');
  const seam = await page.evaluate(() => {
    const k = studio.model.curvatures;
    return [k.at(-1), -k[0]].map(v => v.toFixed(4)).join(', ');
  });
  assert.ok((await plot.getAttribute('aria-label')).includes(seam));
  await plot.press('ArrowRight');
  assert.equal(await selected(), 0);
  await page.click('#analysisProfile');
  await page.click('#stepFlow');
  assert.equal(await selected(), 0);
  await page.keyboard.press('Escape');
  assert.equal(await selected(), -1);

  // Dragging the phase diagram must update before release, yet undo as one edit.
  const before = await pose();
  await page.mouse.move(...await diagram(110, 18));
  await page.mouse.down();
  await page.mouse.move(...await diagram(152, 60), {steps: 5});
  await page.waitForFunction(() => Math.abs(studio.currentPhase - .25) < .003);
  await page.mouse.move(...await diagram(110, 102), {steps: 5});
  await page.mouse.up();
  assert.ok(Math.abs(await page.evaluate(() => studio.currentPhase) - .5) < .003);
  await page.click('#undoPose');
  assert.deepEqual(await pose(), before);

  await page.click('#toggleViewportAnalysis');
  await render();
  for (let i = 0; i < 9; i++) {
    const xy = await vertex(i);
    assert.ok(await page.evaluate(([x, y]) =>
      document.elementFromPoint(x, y) === studio.renderer.domElement, xy), 'Vertex ' + i + ' hidden');
  }
  await page.click('#pinPose');
  await page.click('#splitPose');
  await render();
  const xy = await vertex(5);
  await page.mouse.click(...xy);
  await render();
  const marker = await page.locator('#profileVertex').boundingBox();
  assert.ok(Math.abs(marker.x + marker.width / 2 - xy[0]) < 1);
  const ref = await page.locator('#referenceView').boundingBox();
  const yaw = await page.evaluate(() => studio.cameraState.yaw);
  const x = ref.x + ref.width / 2, y = ref.y + ref.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 30, y);
  await page.mouse.up();
  assert.notEqual(await page.evaluate(() => studio.cameraState.yaw), yaw);
  const d = await distance();
  await page.mouse.wheel(0, -50);
  await page.waitForFunction(old => studio.cameraState.distance < old, d);
  assert.equal(await selected(), 5);
  assert.deepEqual(await pose(), before);
  // A sculpting gesture creates one reversible pose. Undo during a
  // subsequent drag must finish that gesture without leaving stale events.
  await page.click('#clearPose');
  await page.click('#toggleViewportAnalysis');
  await page.evaluate(() => studio.loadSample('generic_k15_noncritical'));
  await render();
  async function drag(i, interrupt = false) {
    const [a, b] = await vertex(i);
    await page.mouse.move(a, b);
    await page.mouse.down();
    await page.mouse.move(a + 2, b + 1);
    assert.equal(await page.evaluate(() => studio.pointerState.mode), 'press');
    await page.mouse.move(a + 15, b - 12, {steps: 5});
    assert.equal(await page.evaluate(() => studio.pointerState.mode), 'vertex');
    if (interrupt) await page.keyboard.press('Control+z');
    await page.mouse.up();
    await render();
    assert.equal(await page.evaluate(() => studio.pointerState.mode), null);
  }
  const unedited = await pose();
  await drag(5);
  const edited = await pose();
  assert.notDeepEqual(edited, unedited);
  await drag(6, true);
  assert.deepEqual(await pose(), edited);
  assert.equal(await selected(), 5);
  await page.click('#undoPose');
  assert.deepEqual(await pose(), unedited);
  await page.click('#redoPose');
  assert.deepEqual(await pose(), edited);
  await page.close();

  // Flow and Hessian arrows share one rigid-motion quotient.
  page = await load(1366, 820);
  await render();
  await page.evaluate(() => {
    const arrows = studio.modelGroup.getObjectByName('Vertex directions');
    window.setArrows = name => {
      const menu = studio.element('motionVectors');
      menu.value = name;
      menu.dispatchEvent(new Event('change', { bubbles: true }));
    };
    window.vectors = () => {
      studio.updateVectors();
      if (!arrows.visible) return null;
      return Array.from({ length: arrows.count }, (_, i) => {
        const matrix = new THREE.Matrix4();
        arrows.getMatrixAt(i, matrix);
        return matrix.elements.slice(4, 7);
      });
    };
  });
  const arrows = () => page.evaluate(() => vectors());
  assert.equal(await arrows(), null);
  await page.evaluate(() => setArrows('flow'));
  // Independently differentiate reconstructed, rigidly aligned vertices.
  const error = () => page.evaluate(() => {
    const {model, Mathematics: K, lastDisplay} = studio;
    const field = model.vectorField(studio.selectedFlow());
    const sample = h => {
      const points = model.displayVertices(model.curvatures.map((q, i) => q + h * field[i])).slice(0, -1);
      const matrix = new THREE.Matrix3().set(...K.bestRotation(points, lastDisplay.points.slice(0, -1)));
      return points.map(p => studio.threeVector(p).applyMatrix3(matrix));
    };
    const plus = sample(1e-6), minus = sample(-1e-6);
    const expected = plus.map((p, i) => p.sub(minus[i]));
    const amplitude = Math.max(...expected.map(v => v.length()));
    const actual = vectors();
    if (!actual) throw new Error(studio.element('motionVectors').title);
    return Math.max(...expected.map((v, i) =>
      v.multiplyScalar(0.5 / amplitude).distanceTo(studio.threeVector(actual[i]))));
  });
  assert.ok(await error() < 1e-6);
  const forward = await arrows();
  await page.click('#reverseFlow');
  const backward = await arrows();
  assert.ok(Math.max(...backward.flat().map((x, i) => Math.abs(x + forward.flat()[i]))) < 1e-6);
  await page.click('#reverseFlow');
  await page.selectOption('#flow', '-1');
  assert.ok(await error() < 1e-6);
  await page.selectOption('#flow', '1');
  await page.click('#analysisTab');
  await page.evaluate(() => {
    const tool = studio.element('analysisView');
    tool.value = 'hessian';
    tool.dispatchEvent(new Event('change'));
  });
  await page.click('[data-h=measure]');
  await page.check('[data-h=arrows]');
  const sceneWithMode = await page.evaluate(() => studio.captureScene());
  assert.equal(sceneWithMode.view.vectors, 'off');
  const measured = await arrows();
  assert.ok(measured && measured.length === 9);
  const phaseIndex = await page.evaluate(() => {
    const input = document.querySelector('[data-h=mode]');
    for (let i = 1; i <= Number(input.max); i++) {
      input.value = i;
      input.dispatchEvent(new Event('input'));
      if (Math.abs(studio.selectedHessianMode().value) < 1e-8) return i;
    }
  });
  assert.ok(phaseIndex);
  // At this critical circle the kernel direction is the flow up to sign.
  const phase = await arrows();
  const mismatch = sign => Math.max(...phase.flat().map((x, i) => Math.abs(x - sign * forward.flat()[i])));
  assert.ok(Math.min(mismatch(1), mismatch(-1)) < 1e-6);
  await page.click('#stepFlow');
  assert.equal(await arrows(), null, 'Hessian measurement must not survive a changed pose');
  // Older scenes could contain a mode name without a measurement.
  sceneWithMode.view.vectors = 'hessian';
  await page.evaluate(scene => studio.restoreScene(scene), sceneWithMode);
  assert.equal(await page.inputValue('#motionVectors'), 'off');
  assert.ok(!await page.isChecked('[data-h=arrows]'));
  await page.click('#motionTab');
  await page.evaluate(() => { studio.loadSample('generic_k15_noncritical'); setArrows('flow'); });
  await page.selectOption('#flow', '2');
  assert.ok(await error() < 1e-6);
  await page.evaluate(() => studio.loadSample('right_angle_k8_oriented'));
  assert.equal(await arrows(), null, 'Do not normalise a vanishing field');
  await page.evaluate(() => studio.generateCritical(61, 3, 1, 0.04));
  assert.equal(await page.evaluate(() => studio.model.n), 61);
  assert.equal(await arrows(), null, 'Arrow count limited on large rings');
  await page.close();

  // Pinch starting on a draggable vertex. Neither finger edits the ring.
  page = await load(390, 844, true);
  await render();
  const [u, v] = await vertex(4);
  await page.touchscreen.tap(u, v);
  assert.equal(await selected(), 4);
  await page.check('#showHandles');
  const camera = await distance();
  const session = await page.context().newCDPSession(page);
  const touch = (type, positions) => session.send('Input.dispatchTouchEvent', {
    type, touchPoints: positions.map(([x, y], id) => ({x, y, id})),
  });
  await touch('touchStart', [[u, v]]);
  await touch('touchStart', [[u, v], [u - 70, v]]);
  await touch('touchMove', [[u + 20, v], [u - 90, v]]);
  await touch('touchEnd', []);
  assert.ok(await distance() < camera);
  assert.deepEqual(await pose(), initial);
  await page.click('#toggleConfiguration');
  await touch('touchStart', [await diagram(110, 18)]);
  await touch('touchMove', [await diagram(152, 60)]);
  await touch('touchEnd', []);
  await page.waitForFunction(() => Math.abs(studio.currentPhase - .25) < .003);
  assert.deepEqual(errors, []);
  console.log('Studio geometry, chart, comparison, vector and touch checks passed.');
}).catch(error => { console.error(error); process.exitCode = 1; });
