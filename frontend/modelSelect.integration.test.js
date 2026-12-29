import { describe, it, expect, afterAll } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import './persist.js';
import './bases.js';
import './app.js';

/* Integration test: mounts the REAL model <select> markup extracted from
   index.html under Alpine (jsdom) and exercises both manual dropdown switches
   and adoptSettings('all') to verify there are no async watcher races. */

const SPECS = [
  {
    id: 'sana', label: 'SANA', badge_label: 'SANA', name_patterns: ['sana'],
    default_steps: 20, default_cfg: 4.5, variant_defaults: [],
    allowed_samplers: ['euler_flowmatch_dynshift', 'euler_flowmatch_shift1'],
    capabilities: { ...window.DEFAULT_SD_CAPS, resolutionStep: 32, schedulerSwap: true },
  },
  {
    id: 'zimage', label: 'Z-Image', badge_label: 'ZI', name_patterns: ['z-image'],
    default_steps: 28, default_cfg: 4.0,
    variant_defaults: [{ substring: 'turbo', steps: 9, cfg: 0.0, cfg_locked: true }],
    allowed_samplers: ['euler_flowmatch_dynshift', 'euler_flowmatch_shift1'],
    capabilities: { ...window.DEFAULT_SD_CAPS, resolutionStep: 16, schedulerSwap: false },
  },
];

const MODELS = [
  { key: 'sana1', base: 'sana', name: 'SANA 1.5' },
  { key: 'zi1', base: 'zimage', name: 'Z-Image-Turbo' },
];

function modelSelectHtml() {
  const html = readFileSync(path.resolve(process.cwd(), 'frontend', 'index.html'), 'utf8');
  const m = html.match(/<select[^>]*x-model="modelKey"[\s\S]*?<\/select>/);
  if (!m) throw new Error('modelKey <select> not found in index.html');
  return m[0];
}

const tick = (ms = 30) => new Promise(r => setTimeout(r, ms));

let hostEl = null;

async function mount() {
  window.setBaseSpecs(SPECS);
  if (!window.__modelSelectAlpineLoaded) {
    document.body.innerHTML = '';
    await import('./vendor/alpine.min.js');
    await tick(30);
    window.__modelSelectAlpineLoaded = true;
  }

  window.modelSelectHost = function modelSelectHost() {
    const c = window.app();
    c.init = () => {};
    c.models = [...MODELS];
    c.selectModel('sana1');
    return c;
  };

  document.body.innerHTML = '';
  hostEl = document.createElement('div');
  hostEl.setAttribute('x-data', 'modelSelectHost()');
  hostEl.innerHTML = modelSelectHtml();
  document.body.appendChild(hostEl);
  await window.Alpine.initTree(hostEl);
  await tick(30);
}

const state = () => window.Alpine.$data(hostEl);
const selectEl = () => hostEl.querySelector('select');

describe('model <select> in index.html (Alpine integration)', () => {
  afterAll(() => window.Alpine?.stopObservingMutations?.());

  it('manual dropdown change invokes selectModel and applies defaults + step', async () => {
    await mount();
    expect(state().modelKey).toBe('sana1');
    expect(state().resolutionStep).toBe(32);
    expect(state().steps).toBe(20);

    const sel = selectEl();
    sel.value = 'zi1';
    sel.dispatchEvent(new window.Event('change', { bubbles: true }));
    await tick(30);

    expect(state().modelKey).toBe('zi1');
    expect(state().resolutionStep).toBe(16);
    expect(state().steps).toBe(9);
    expect(state().cfg).toBe(0);
  });

  it('adoptSettings("all") switches model without async watcher clobbering size or steps', async () => {
    await mount();
    expect(state().resolutionStep).toBe(32);

    state().selectedImageMeta = {
      prompt: 'portrait', negative_prompt: '', model_key: 'zi1',
      width: 912, height: 1024, steps: 8, cfg: 0,
      cfg_rescale_multiplier: 0, sampler: 'euler_flowmatch_dynshift',
      prediction_type: 'default', seed: 77,
    };
    state().adoptSettings('all');

    // Immediate synchronous state
    expect(state().modelKey).toBe('zi1');
    expect(state().resolutionStep).toBe(16);
    expect(state().width).toBe(912);
    expect(state().steps).toBe(8);

    // Still intact after Alpine microtasks/timers flush (no $watch race)
    await tick(40);
    expect(state().modelKey).toBe('zi1');
    expect(selectEl().value).toBe('zi1');
    expect(state().width).toBe(912);
    expect(state().steps).toBe(8);
    expect(state().cfg).toBe(0);
  });
});
