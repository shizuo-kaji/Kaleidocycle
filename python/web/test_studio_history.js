/* Optional browser regression checks. Set PLAYWRIGHT_MODULE to an existing
 * installation of playwright or playwright-core if it is outside NODE_PATH. */
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

async function browserTest(callback) {
  let chromium;
  const candidates = process.env.PLAYWRIGHT_MODULE
    ? [process.env.PLAYWRIGHT_MODULE] : ['playwright', 'playwright-core'];
  for (const name of candidates) {
    try {
      chromium = require(name).chromium;
      if (chromium) break;
    } catch (error) {
      if (error.code !== 'MODULE_NOT_FOUND') throw error;
    }
  }
  if (!chromium) {
    console.log('Skipped Studio browser checks (Playwright unavailable).');
    return;
  }
  let browser;
  try {
    browser = await chromium.launch({args: ['--enable-unsafe-swiftshader']});
  } catch (error) {
    if (!/Executable doesn't exist|executable doesn't exist|executable not found/i.test(error.message)) throw error;
    console.log('Skipped Studio browser checks (Chromium unavailable).');
    return;
  }
  try {
    await callback(browser, pathToFileURL(path.join(__dirname, 'index.html')).href);
  } finally {
    await browser.close();
  }
}
module.exports = {browserTest};

if (require.main === module) browserTest(async (browser, url) => {
  const page = await browser.newPage({viewport: {width: 1366, height: 820}});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(url);
  await page.waitForFunction(() => window.KaleidocycleStudio?.model);
  assert.equal(await page.isDisabled('#undoPose'), true);

  await page.evaluate(() => {
    const studio = window.KaleidocycleStudio, history = studio.history;
    const check = (ok, msg) => { if (!ok) throw new Error(msg); };
    const read = () => {
      const s = history.capture();
      history.validate(s);
      return JSON.stringify([
        s.state, s.initialState, s.startLabel, s.previousStart, s.initialPoseEdit, s.poseEdit,
        s.phase, s.source.name, s.source.fileName, s.source.sampleKey, s.source.sampleMirror,
        s.source.samplePhase, s.source.generated, s.source.circle, s.comment, s.selectedVertex,
        s.flow, s.flowTime, s.flowTimes, s.projectionCounter,
      ]);
    };
    function action(label, fn) {
      const before = read();
      fn();
      const after = read();
      check(before !== after, label + ' did not change the model');
      history.undo();
      check(read() === before, 'Undo ' + label);
      history.redo();
      check(read() === after, 'Redo ' + label);
    }
    studio.selectVertex(3);
    action('single step', studio.stepFlow);
    action('set start', () => studio.controls.setInitial.click());
    action('another step', studio.stepFlow);
    action('previous start', () => studio.element('undoStart').click());
    action('return to start', studio.resetShape);
    action('playback as one gesture', () => {
      studio.setRunning(true);
      for (let i = 0; i < 10; i++) studio.stepFrame(0.013, performance.now());
      studio.setRunning(false);
    });
    action('phase slider as one gesture', () => {
      for (let i = 0; i <= 5; i++) {
        studio.queuePhase(0.8 + i * 0.01, i === 5);
        studio.stepFrame(0, performance.now());
      }
    });
    const samplePhase = studio.samplePhase;
    action('mirror sample', studio.mirrorModel);
    check(studio.samplePhase === samplePhase, 'Mirror retains the saved sample phase');
    check(studio.selectedVertex === 3, 'Mirror retains the selected hinge label');
    action('load file', () => studio.loadData(studio.samples.generic_k8_nonoriented, 'custom.json.json'));
    check(studio.currentFileName === 'custom.json' && studio.currentSampleKey === '', 'Dropped file provenance');
    action('load sample', () => studio.loadSample('generic_k15_noncritical'));
    action('generic flow', studio.stepFlow);
    action('torsion', () => {
      studio.queueTorsion(studio.model.torsionAngle + 0.01, true);
      studio.stepFrame(0, performance.now());
    });
    studio.element('analysisTab').click();
    const view = studio.element('analysisView');
    view.value = 'optimisation';
    view.dispatchEvent(new Event('change', { bubbles: true }));
    action('optimisation', () => {
      studio.element('optimizerRun').click();
      for (let i = 0; i < 3; ++i) studio.optimizer.tick();
      studio.optimizer.pause();
    });
    studio.element('motionTab').click();
    action('generated knot', () => studio.generateKnot(5, 2));
    action('mirror knot', studio.mirrorModel);
    action('generated circle', () => studio.generateCritical(11, 5, 2, 0.23));
    action('mirror circle', studio.mirrorModel);
    action('step after mirror', studio.stepFlow);
    const frame = history.capture(), model = studio.model;
    studio.stepFlow();
    studio.selectVertex(2);
    history.restoreFrame(frame);
    check(studio.model === model && studio.selectedVertex === 2, 'Trace keeps the model and selected vertex');
    check(studio.model.flowTime === frame.flowTime, 'Trace restores the flow clock');
    const saved = read();
    history.restore(JSON.parse(JSON.stringify(history.capture())));
    check(read() === saved, 'Scene round trip');
    for (const corrupt of [
      s => { s.state.initialFrame[0] = -12; },
      s => { s.initialState.curvatures.length = 0; },
      s => { s.flowTimes = {1: null}; },
      s => { s.source.sign *= -1; },
      s => { s.displayRotation = null; },
      s => { s.source.sampleKey = '__proto__'; },
    ]) {
      const data = JSON.parse(JSON.stringify(history.capture()));
      corrupt(data);
      let rejected = false;
      try { history.restore(data); } catch { rejected = true; }
      check(rejected && read() === saved, 'Invalid scene must leave the current pose intact');
    }
    history.undo();
    studio.stepFlow();
    check(studio.element('redoPose').disabled, 'A new edit discards redo');
    const initial = read();
    studio.queuePhase(0.9, true);
    history.undo(); // Before the animation loop has applied the input.
    check(read() === initial, 'Undo at a pending phase change');
    studio.setRunning(true);
    studio.stepFrame(0.015, performance.now());
    history.undo();
    check(!studio.running && read() === initial, 'Undo during playback');
  });

  const time = () => page.evaluate(() => window.KaleidocycleStudio.model.flowTime);
  const before = await time();
  await page.click('#stepFlow');
  const after = await time();
  assert.notEqual(before, after);
  await page.keyboard.press('Control+z');
  assert.equal(await time(), before);
  await page.keyboard.press('Control+Shift+z');
  assert.equal(await time(), after);
  await page.evaluate(() => {
    const s = window.KaleidocycleStudio;
    s.loadData(s.samples.generic_k15_noncritical, 'working.json');
    s.stepFlow();
    const c = s.controls;
    c.comment.value = "Preserve this annotation";
    c.comment.dispatchEvent(new Event('input'));
    s.selectVertex(6);
    c.ribbonWidth.value = '0.53';
    c.ribbonWidth.dispatchEvent(new Event('input'));
    c.flow.value = '2';
    c.flow.dispatchEvent(new Event('change'));
    s.cameraState.yaw += 0.5;
    s.updateCamera();
    const read = () => JSON.stringify([s.cameraState.yaw, s.model.comment, c.comment.value, s.selectedVertex,
      s.selectedFlow(), c.ribbonWidth.value]);
    const original = read();
    s.history.undo();
    if (read() !== original || s.model.flowTime !== 0) throw new Error('Undo lost annotation or view');
    s.history.redo();
    if (read() !== original || s.model.flowTime === 0) throw new Error('Redo lost annotation or view');

    // Exercise the actual Closest pose button with a deterministic completed
    // measurement, independent of optional CAD engines and process settings.
    const before = s.model.snapshot(), t = s.model.flowTime;
    const probe = new s.Mathematics.Model(s.model.toJSON());
    probe.advanceFlow(1, .002);
    s.printState.closestApproach = { state: probe.snapshot(), flowTime: t + .002,
      flowTimes: {1: t + .002}, gap: .5, limit: .25, i: 1, j: 4 };
    c.printClosest.disabled = false;
    c.printClosest.click();
    if (s.model.flowTime !== t + .002) throw new Error('No closest pose');
    s.history.undo();
    if (s.model.flowTime !== t || JSON.stringify(before) !== JSON.stringify(s.model.snapshot())) {
      throw new Error('Undo lost the pose before the contact check');
    }
    s.history.redo();
    if (s.model.flowTime !== t + .002) throw new Error('Redo lost the closest pose');
  });
  assert.deepEqual(errors, []);
  console.log('Studio history checks passed.');
}).catch(error => { console.error(error); process.exitCode = 1; });
