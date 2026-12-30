/* Exercise the offline UI through actual downloads and file imports. */
'use strict';
const assert = require('node:assert/strict');
const { browserTest } = require('./test_studio_history.js');

browserTest(async (browser, url) => {
  const page = await browser.newPage({viewport: {width: 1366, height: 820}});
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', r => { if (/^https?:/.test(r.url())) errors.push(r.url()); });
  const go = async hash => {
    await page.goto(url + hash);
    await page.waitForFunction(() => window.KaleidocycleStudio?.model);
    await page.evaluate(() => { window.s = window.KaleidocycleStudio; });
  };
  const click = id => page.locator('#' + id).click();
  const text = id => page.textContent('#' + id);
  const wait = () => page.evaluate(() => new Promise(done =>
    requestAnimationFrame(() => requestAnimationFrame(() => done()))));
  const save = async id => {
    const [download] = await Promise.all([page.waitForEvent('download'),click(id)]);
    const chunks = [];
    for await (const chunk of await download.createReadStream()) chunks.push(chunk);
    return Buffer.concat(chunks);
  };
  const visit = async at => {
    await page.locator('#traceSeek').evaluate((slider, i) => {
      slider.value = i;
      slider.dispatchEvent(new Event('input'));
    }, at);
    await wait();
  };
  await go('#sample=generic_k15_noncritical');
  const share = async sourceOnly => {
    await click('copyLink');
    assert.equal(/source model/i.test(await text('copyModelLink')), sourceOnly);
    return JSON.parse(await save('savePose'));
  };
  await share(false);
  await click('stepFlow');
  const flowed = await share(true);
  assert.ok(flowed.metadata.flow_times['1'] > 0);
  await click('setInitial');
  const reset = await share(true);
  assert.deepEqual(reset.hinges, flowed.hinges);
  await click('stepFlow');
  const stepped = await share(true);
  assert.ok(stepped.metadata.edited_from && !stepped.metadata.flow_times);
  await click('mirrorShape');
  await share(true);
  await page.evaluate(() => { s.loadSample('generic_k15_noncritical'); s.mirrorModel(); });
  await share(false);
  await page.evaluate(() => s.loadSample('generic_k15_noncritical'));
  await click('analysisTab');
  await page.evaluate(() => s.selectVertex(6));
  await click('toggleTrace');
  await page.selectOption('#traceMetric', 'paired');
  await visit(160);
  const csv = (await save('traceCSV')).toString().trim().split('\r\n');
  assert.equal(csv.length,162);
  const finalRow = csv.at(-1).split(',');
  assert.equal(Number(finalRow[csv[0].split(',').indexOf('delta_time')]).toFixed(6), '0.001875');
  assert.equal(Number(finalRow[8]).toFixed(3), '-0.972');
  assert.equal(Number(finalRow.at(-1)).toFixed(3), '1.161');
  await click('pinPose');
  await visit(68);
  assert.match(await text('compareReadout'), /Δκ\[6\]/);
  await click('splitPose');
  await wait();
  await click('openCapture');
  const pair = await save('captureView');
  assert.equal(pair.readUInt32BE(16), 2 * await page.evaluate(() => s.renderer.domElement.width));
  await click('splitPose');
  await click('stepFlow');
  await wait();
  assert.ok(await page.isVisible('#tracePrevious'));
  await click('tracePrevious');
  assert.equal(await page.inputValue('#traceMetric'), 'paired');
  assert.equal((await save('traceCSV')).toString().trim(), csv.join('\r\n'));
  // A branch can have a paired prefix but a single-flow tail. Repeating
  // the comparison must not turn that whole branch into a paired run.
  await click('tracePrevious');
  await page.selectOption('#traceMetric','paired');
  await click('tracePrevious');
  await visit(60);
  assert.equal(await page.inputValue('#traceMetric'),'curvature');
  await click('motionTab');
  await click('mirrorShape');
  await wait();
  assert.match(await text('compareReadout'), /Δκ\[6\]/);
  await click('undoPose');
  await click('clearPose');
  await click('traceClose');
  await click('analysisTab');
  await click('analysisPortrait');
  await click('reverseFlow');
  await page.evaluate(() => { s.controls.colourMode.value = 'curvature'; s.controls.colourMode.dispatchEvent(new Event('change')); });
  await page.evaluate(() => { s.cameraState.yaw += 0.5; s.updateCamera(); });
  await click('copyLink');
  assert.match(await text('copyModelLink'), /source model/i);
  const file = await save('saveScene');
  const scene = JSON.parse(file);
  assert.equal(scene.view.plot,'portrait');
  assert.equal(scene.pose.selectedVertex,6);
  assert.equal(scene.view.direction,-1);
  await page.evaluate(() => s.loadSample('principal_k9_minimum'));
  await page.setInputFiles('#fileInput',{name:'model.scene.json', mimeType:'application/json',buffer:file});
  await page.waitForFunction(() => s.model.n === 15);
  await wait();
  const restored = await page.evaluate(() => s.captureScene());
  assert.deepEqual(restored.pose.state, scene.pose.state);
  assert.equal(restored.pose.selectedVertex,6);
  assert.equal(restored.pose.camera.yaw,scene.pose.camera.yaw);
  assert.deepEqual(restored.view,scene.view);

  await click('present');
  await wait();
  assert.equal(await page.isVisible('.panel'),false);
  assert.equal(await page.isVisible('#analysisCanvas'),true);
  await click('openCapture');
  assert.ok(!await page.isVisible('#recordTurnOption'));
  await page.selectOption('#captureLayout','analysis');
  await page.selectOption('#captureBackground','paper');
  const image = await save('captureView');
  assert.equal(image.toString('ascii',1,4),'PNG');
  assert.ok(image.readUInt32BE(16) > await page.evaluate(() => s.renderer.domElement.width));
  await page.keyboard.press('Escape');
  await wait();
  assert.ok(await page.isVisible('.panel'));
  assert.equal(await page.evaluate(() => s.selectedVertex), 6);
  await click('openCapture');
  await page.selectOption('#captureLayout','model');
  await page.selectOption('#captureBackground','transparent');
  assert.ok(await page.isDisabled('#startRecording'));
  const png = await save('captureView');
  const alpha = await page.evaluate(async bytes => {
    const bitmap = await createImageBitmap(new Blob([new Uint8Array(bytes)],{ type:'image/png' }));
    const context = document.createElement('canvas').getContext('2d');
    context.drawImage(bitmap,0,0);
    return context.getImageData(0,0,1,1).data[3];
  }, [...png]);
  assert.equal(alpha,0);

  // Restore a zoomed scene from a different viewport aspect. The
  // ResizeObserver must not apply the dock's scale correction twice.
  await click('toggleViewportAnalysis');
  await wait();
  const dock = await page.evaluate(() => s.captureScene());
  await click('toggleViewportAnalysis');
  if (await page.isVisible('#configurationOverlay')) await click('toggleConfiguration');
  await wait();
  await page.evaluate(data => s.restoreScene(data), dock);
  await wait();
  assert.ok(Math.abs(await page.evaluate(() => s.cameraState.distance) - dock.pose.camera.distance) < 1e-8);
  await click('analysisTab');
  await page.evaluate(() => s.loadSample('counterexample_k12_self_crossing'));
  await click('toggleTrace');
  // Two frames under 45 ms apart would normally share one stored point.
  // Starting distance measurements must not overwrite the preceding sample.
  const times = await page.evaluate(() => {
    const tick = performance.now() + 500;
    s.setRunning(true);
    s.stepFrame(.001, tick);
    s.trace.update(tick);
    const before = s.trace.saveLocal().frames.at(-1);
    s.stepFrame(.001, tick + 16);
    s.trace.update(tick + 16);
    s.element('traceMetric').value = 'gap';
    s.element('traceMetric').dispatchEvent(new Event('change'));
    s.setRunning(false);
    const after = s.trace.saveLocal().frames.at(-1);
    return [before.gap, after.gap, before.data.flowTime, after.data.flowTime, s.model.flowTime];
  });
  assert.equal(times[0], null);
  assert.ok(Number.isFinite(times[1]) && times[2] !== times[3]);
  assert.equal(times[3], times[4]);
  await page.keyboard.press('m');
  await wait();
  assert.ok(await page.isHidden('#traceCrossing'));
  await page.keyboard.press('m');
  await wait();
  assert.ok(await page.isVisible('#traceCrossing'));
  assert.deepEqual(await page.evaluate(() => {
    const source = s.trace.saveLocal().frames[0].data.source;
    return [source.sampleKey, source.sampleMirror];
  }), ['counterexample_k12_self_crossing', false]);

  // Force an unresolved time step, even on machines that can normally
  // finish this comparison. The previous quantity and data must survive.
  await page.selectOption('#traceMetric', 'linking');
  const beforeFailure = await text('traceValue');
  await page.evaluate(() => {
    const proto = s.Mathematics.Model.prototype;
    const original = proto.advanceFlow;
    try {
      proto.advanceFlow = () => 0;
      const menu = s.element('traceMetric');
      menu.value = 'paired';
      menu.dispatchEvent(new Event('change'));
    } finally { proto.advanceFlow = original; }
  });
  assert.equal(await page.inputValue('#traceMetric'), 'linking');
  assert.equal(await text('traceValue'), beforeFailure);
  await click('traceCrossing');
  await wait();
  assert.ok(await page.isVisible('#crossingPoint'));
  const rows = (await save('traceCSV')).toString().trim().split('\r\n');
  assert.equal(rows.length,202);
  assert.equal(Number(rows[1].split(',')[12]).toFixed(1),'4.5');
  assert.deepEqual(rows[101].split(',').slice(11,13),['','']);
  assert.equal(Number(rows[201].split(',')[12]).toFixed(1),'2.5');
  await visit(200);
  assert.ok(!await page.isVisible('#crossingPoint'));
  await click('openCapture');
  await page.selectOption('#captureLayout','trace');
  await page.selectOption('#captureBackground','studio');
  if (await page.evaluate(() => typeof MediaRecorder !== 'undefined' && !!HTMLCanvasElement.prototype.captureStream)) {
    await page.evaluate(() => {
      const proto = CanvasRenderingContext2D.prototype;
      const draw = proto.drawImage;
      window.framesChecked = [];
      proto.drawImage = function(source, ...args) {
        if (source === s.renderer.domElement && args.length === 4) {
          framesChecked.push([source.width, source.height, args[2], args[3],
            s.trace.saveLocal().frames.at(-1).data.flowTime, s.model.flowTime]);
        }
        return draw.call(this,source,...args);
      };
      window.resetDrawing = () => { proto.drawImage = draw; };
    });
    await click('startRecording');
    await click('playFlow');
    await page.waitForTimeout(180);
    await page.setViewportSize({width:1220, height:730});
    await page.waitForTimeout(350);
    const clip = await save('recordView');
    const frames = await page.evaluate(() => { resetDrawing(); return framesChecked; });
    assert.ok(new Set(frames.map(f => f[0])).size > 1);
    assert.ok(frames.every(([w,h,dw,dh]) => Math.abs(w/h - dw/dh) < 1e-9));
    assert.ok(frames.every(f => f[4] === f[5]));
    assert.ok(clip.length > 512);
    await click('playFlow');
  } else await page.keyboard.press('Escape');
  await page.setViewportSize({width:840, height:780});
  await wait();
  assert.ok(await page.evaluate(() => {
    const play = s.controls.play.getBoundingClientRect();
    return s.renderer.domElement.getBoundingClientRect().bottom <= play.top &&
      play.bottom <= s.element('tracePanel').getBoundingClientRect().top;
  }), 'Tablet playback must stay between the model and trace');
  await page.setViewportSize({width:390, height:844});
  await wait();
  const fit = await page.evaluate(() => {
    const rect = id => document.getElementById(id).getBoundingClientRect();
    return s.renderer.domElement.getBoundingClientRect().bottom <= rect('playFlow').top &&
      rect('traceGraph').bottom <= rect('analysisCanvas').top &&
      rect('analysisCanvas').bottom <= innerHeight && document.body.scrollWidth === innerWidth;
  });
  assert.equal(fit,true);
  await click('present');
  await page.setViewportSize({width:1366,height:820});
  await wait();
  assert.ok(await page.isVisible('#analysisCanvas'));
  await page.keyboard.press('Escape');
  await wait();
  assert.ok(await page.isVisible('#analysisCanvas'));

  if (await page.evaluate(() => typeof MediaRecorder !== 'undefined' && !!HTMLCanvasElement.prototype.captureStream)) {
    await page.goto('about:blank');
    await go('#circle=9,3,1&phase=0.1234');
    await click('reverseFlow');
    await click('openCapture');
    await page.check('#recordTurn');
    const initial = await page.evaluate(() => [s.phaseTurn().duration, s.currentPhase, s.model.curvatures]);
    assert.ok(initial[0] < 0);
    const [clip] = await Promise.all([page.waitForEvent('download',{timeout:35000}), click('startRecording')]);
    assert.equal(await clip.failure(), null);
    const result = await page.evaluate(() => [s.model.flowTime, s.currentPhase, s.model.curvatures, s.running]);
    assert.equal(result[3],false);
    assert.ok(Math.abs(result[0]-initial[0]) < 1e-10);
    assert.ok(Math.abs(result[1]-initial[1]) < 1e-10);
    assert.ok(result[2].every((q,i) => Math.abs(q-initial[2][i]) < 1e-10));
    await click('undoPose');
    assert.equal(await page.evaluate(() => s.model.flowTime),0);
  }
  await page.goto('about:blank');
  await go('#sample=principal_k9_minimum');
  await click('mirrorShape');
  await click('pinPose');
  await click('undoPose');
  await wait();
  assert.doesNotMatch(await text('compareReadout'), /No vertex match/);
  await click('clearPose');
  if (await page.isVisible('#configurationOverlay')) await click('toggleConfiguration');
  await page.setViewportSize({width:736,height:414});
  await click('present');
  await wait();
  assert.ok(await page.isHidden('#motionTab'));
  assert.equal(await page.evaluate(() => s.viewport.clientWidth),736);
  await page.keyboard.press('Escape');
  await page.setViewportSize({width:1366, height:820});
  await click('printTab');
  await page.waitForFunction(() => s.fdm.ready, undefined, {timeout:30000});
  await click('fdmPreview');
  await page.waitForFunction(() => s.onPrintBed());
  await wait();
  const bedCamera = await page.evaluate(() => {
    s.cameraState.yaw += .74;
    s.cameraState.distance *= 1.25;
    s.updateCamera();
    const saved = s.captureScene();
    saved.view.vectors = 'flow';
    s.restoreScene(saved);
    return saved.pose.camera;
  });
  await page.waitForFunction(() => s.fdm.ready && s.onPrintBed(), undefined, {timeout:30000});
  await wait();
  assert.equal(await page.inputValue('#motionVectors'), 'off');
  const restoredCamera = await page.evaluate(() => s.captureScene().pose.camera);
  assert.equal(restoredCamera.yaw, bedCamera.yaw);
  assert.ok(Math.abs(restoredCamera.distance - bedCamera.distance) < 1e-8);
  assert.deepEqual(errors,[]);
  console.log('Trace, branch recovery, comparison, scene, image, clip and mobile layout checks passed.');
}).catch(error => { console.error(error); process.exitCode = 1; });
