/* Number entry must not interrupt a preview until the edit is committed. */
'use strict';
const assert = require('node:assert/strict');
const {browserTest} = require('./test_studio_history.js');

browserTest(async (browser, url) => {
  const page = await browser.newPage({viewport: {width: 1366, height: 880}});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(url);
  await page.waitForFunction(() => window.KaleidocycleStudio?.model);
  const sizes = () => page.evaluate(() => ['fdmEdge', 'fdmWidth', 'fdmGap']
    .map(id => document.getElementById(id).valueAsNumber));
  const ready = () => page.waitForFunction(() => window.KaleidocycleStudio.fdm.ready &&
    !document.getElementById('fdm3mf').disabled, null, {timeout: 60000});
  const preview = () => page.evaluate(() => ({
    mesh: window.KaleidocycleStudio.fdm.group.children[0]?.uuid,
    checks: document.getElementById('fdmChecks').textContent,
    size: document.getElementById('fdmSize').textContent,
    builds: window.printBuilds,
  }));
  // Pause longer than the delayed mesh builds to catch recalculation while typing.
  const pause = () => page.waitForTimeout(350);
  await page.click('#printTab');
  await ready();
  assert.match(await page.textContent('#fdmModel'), /K9/);
  assert.deepEqual(await sizes(), [34, 20, 0.35]);
  await page.evaluate(() => {
    const studio = window.KaleidocycleStudio;
    const load = studio.loadPrintEngine;
    window.printBuilds = 0;
    studio.loadPrintEngine = (...args) => { window.printBuilds++; return load(...args); };
  });
  const first = await preview();
  assert.ok(first.mesh);
  assert.match(first.checks, /0\.35 mm/);
  assert.match(await page.textContent('#fdmAdvice'), /^Bambu Studio/);
  await page.fill('#fdmEdge', '12');
  assert.match(await page.textContent('#printFitTip'), /Enter.*Esc/);
  await page.press('#fdmEdge', 'Tab');
  assert.equal(await page.inputValue('#fdmEdge'), '34', 'Leaving an invalid edge restores its last value');
  await page.fill('#fdmEdge', '34.0');
  await page.press('#fdmEdge', 'Enter');
  await pause();
  assert.deepEqual(await preview(), first, 'Equivalent numbers must keep the preview');

  await page.fill('#fdmEdge', '3');
  await pause();
  assert.deepEqual(await preview(), first, 'Incomplete edge must retain the mesh');
  await page.press('#fdmEdge', '6');
  await pause();
  assert.deepEqual(await preview(), first, 'Valid text must wait for confirmation');
  await page.press('#fdmEdge', 'Enter');
  // A pending build must not pick up a half-typed value in the next box.
  await page.fill('#fdmWidth', '2');
  await ready();
  const edited = await preview();
  assert.equal(edited.builds, 1, 'Enter followed by blur must build only once');
  assert.match(await page.textContent('#fdmAdvice'), /Starting point only/);
  assert.notEqual(edited.mesh, first.mesh);
  assert.notEqual(edited.size, first.size);
  assert.equal(await page.inputValue('#fdmWidth'), '2');

  await page.press('#fdmWidth', 'Enter');
  assert.equal(await page.inputValue('#fdmWidth'), '2', 'Keep the invalid edit available for correction');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'fdmWidth');
  assert.deepEqual(await preview(), edited, 'Invalid Enter must retain the preview');
  await page.press('#fdmWidth', '2');
  await page.press('#fdmWidth', 'Escape');
  await page.fill('#fdmGap', '0');
  await pause();
  assert.deepEqual(await preview(), edited, 'Escape and incomplete clearance must not rebuild');
  assert.equal(Number(await page.inputValue('#fdmWidth')), 20);
  await page.fill('#fdmGap', '0.40');
  await page.press('#fdmGap', 'Tab');
  await ready();
  const confirmed = await preview();
  assert.equal(confirmed.builds, 2);
  assert.match(confirmed.checks, /0\.40 mm/);
  const [file] = await Promise.all([page.waitForEvent('download'), page.click('#fdmTrial')]);
  assert.match(file.suggestedFilename(), /_E36_H20_gap0\.40\.3mf$/);

  const fit = () => page.getAttribute('#fdmFit', 'data-fit-state');
  await page.fill('#fdmBed', '80');
  await pause();
  assert.equal(await fit(), 'fits');
  await page.press('#fdmBed', 'Enter');
  assert.equal(await fit(), 'wide');
  assert.ok(await page.isDisabled('#fdm3mf'));
  assert.deepEqual(await preview(), confirmed, 'Bed size only affects placement and fit');

  await page.check('#printProcess input[value="pin"]');
  await page.waitForFunction(() => window.KaleidocycleStudio.printState.unit?.cfg.usesPins);
  const pinEdge = () => page.evaluate(() => window.KaleidocycleStudio.printState.unit?.cfg.edge_length);
  const original = await pinEdge();
  await page.fill('#printEdge', '32');
  await pause();
  assert.equal(await pinEdge(), original);
  await page.press('#printEdge', 'Tab');
  await page.waitForFunction(() => window.KaleidocycleStudio.printState.unit?.cfg.edge_length === 32);

  await page.click('#browseExamples');
  await page.click('#exampleTopics button[data-topic="3D print"]');
  await page.click('button[data-key="print-k7-m3-j1"]');
  await ready();
  assert.deepEqual(await sizes(), [34, 16.8, 0.4], 'Keep the sliced library dimensions');
  assert.equal(await fit(), 'fits');
  assert.doesNotMatch(await page.textContent('#fdmAdvice'), /initial layer height/);
  await page.click('#fdmDefaults');
  await ready();
  assert.deepEqual(await sizes(), [34, 20, 0.35]);
  assert.match(await page.textContent('#fdmModel'), /K7/);
  assert.match(await page.textContent('#fdmAdvice'), /Test joints only.*0\.10 mm/);
  // Check advice before the delayed builds, including the separate support-free fit.
  const settings = await page.evaluate(() => {
    const { fdm, element } = window.KaleidocycleStudio;
    const advice = (n, design) => {
      fdm.loadPreset(fdm.presets.find(p => p.n === n));
      element('fdmDefaults').click();
      element(design).click();
      return element('fdmAdvice').textContent;
    };
    const ribbon = advice(8, 'fdmRibbon');
    const frame = advice(9, 'fdmFrame');
    const diamond = advice(12, 'fdmDiamond');
    element('fdmSupportFree').click();
    const gap = element('fdmGap').valueAsNumber;
    element('fdmRing').click();
    return {ribbon, frame, diamond, gap, ring: element('fdmAdvice').textContent};
  });
  assert.match(settings.ribbon, /^Bambu Studio.*Classic.*0\.42 mm/);
  assert.match(settings.frame, /^Bambu Studio.*0\.45 mm/);
  assert.match(settings.diamond, /^Bambu Studio.*0\.48 mm/);
  assert.equal(settings.gap, 0.40);
  assert.match(settings.ring, /^Bambu Studio.*22°.*Classic.*0\.42 mm/);
  assert.deepEqual(await sizes(), [34, 20, 0.35]);
  assert.deepEqual(errors, []);
  console.log('Studio print dimension editing and library settings passed.');
}).catch(error => { console.error(error); process.exitCode = 1; });
