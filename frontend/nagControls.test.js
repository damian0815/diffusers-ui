/* Frontend tests for the NAG controls (diffusers-ui-cx3).

   Two layers:
   1. Component logic on the REAL app() object — nagControlsVisible() gating and
      the enqueue body carrying nag_scale/nag_tau/nag_alpha.
   2. Markup assertions on the REAL index.html — the same drift guard the
      info-overlay test uses: the negative-prompt block must be gated to appear
      for a nag base even at CFG 0, and the NAG Strength input must bind the
      persisted state. */
import { describe, it, expect, beforeEach, afterAll } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import './persist.js';
import './bases.js';
import './app.js';

// One nag-capable and one nag-free spec, in the exact shape
// spec_to_public_dict() serves (only the fields this test reads).
const SPECS = [
  { id: 'zimage', label: 'Z-Image', badge_label: 'Z-Image', name_patterns: ['z-image'],
    variant_defaults: [{ substring: 'turbo', steps: 9, cfg: 0.0, cfg_locked: true }],
    allowed_samplers: ['euler_flowmatch_dynshift'],
    capabilities: { resolutionStep: 16, preview: 'taef1', schedulerSwap: false,
                    stepCallback: true, compel: true, cfgRescale: false,
                    img2img: false, loras: true, merges: false, quantization: true,
                    trainedNull: false, nag: true } },
  { id: 'sana', label: 'SANA', badge_label: 'sana', name_patterns: ['sana'],
    capabilities: { resolutionStep: 32, preview: 'sana', schedulerSwap: true,
                    stepCallback: true, compel: true, cfgRescale: false,
                    img2img: true, loras: true, merges: true, quantization: true,
                    trainedNull: true, nag: false } },
];

function nagApp(base, name = 'test-model') {
  window.setBaseSpecs(SPECS);
  const c = window.app();
  c.models = [{ key: 'm1', name, base }];
  c.modelKey = 'm1';
  return c;
}

describe('nagControlsVisible() — NAG control gating', () => {
  it('appears for a nag-capable base at CFG 0 (the turbo lock)', () => {
    const c = nagApp('zimage', 'Z-Image-Turbo');
    c.cfg = 0.0;
    expect(c.nagControlsVisible()).toBe(true);
  });

  it('appears for a nag-capable base at any CFG <= 1', () => {
    const c = nagApp('zimage', 'Z-Image-Base');
    c.cfg = 1.0;
    expect(c.nagControlsVisible()).toBe(true);
  });

  it('stays hidden once CFG > 1 (normal CFG owns the negative)', () => {
    const c = nagApp('zimage', 'Z-Image-Base');
    c.cfg = 4.0;
    expect(c.nagControlsVisible()).toBe(false);
  });

  it('stays hidden for bases without the nag capability', () => {
    const c = nagApp('sana');
    c.cfg = 0.0;
    expect(c.nagControlsVisible()).toBe(false);
  });

  it('follows the effective (locked) CFG, not just the typed one', () => {
    const c = nagApp('zimage', 'Z-Image-Turbo');
    c.cfg = 7.5;               // stale typed value…
    expect(c.cfgLock()).toBe(0);  // …but the model locks CFG to 0
    expect(c.nagControlsVisible()).toBe(true);
    // An explicitly unlocked model falls back to the typed value.
    c.models[0].cfg_locked = false;
    expect(c.nagControlsVisible()).toBe(false);
  });
});

describe('enqueue body carries the NAG request', () => {
  let c;
  beforeEach(() => { localStorage.clear(); c = nagApp('zimage', 'Z-Image-Turbo'); });

  it('sends nag_scale / nag_tau / nag_alpha with defaults', () => {
    const body = c._buildEnqueueBody(false);
    expect(body.batch.nag_scale).toBe(3.0);
    expect(body.batch.nag_tau).toBe(2.5);
    expect(body.batch.nag_alpha).toBe(0.25);
  });

  it('sends the user-changed strength', () => {
    c.nagScale = 5.25;
    expect(c._buildEnqueueBody(false).batch.nag_scale).toBe(5.25);
  });
});

describe('adopting NAG settings from an image', () => {
  it('restores nag state recorded on the image', () => {
    const c = nagApp('zimage', 'Z-Image-Turbo');
    c.nagScale = 3.0;
    c.selectedImageMeta = { nag_scale: 4.5, nag_tau: 3.0, nag_alpha: 0.6,
                            model_key: 'm1', cfg: 0.0, steps: 9,
                            sampler: 'euler_flowmatch_dynshift' };
    c.adoptField('nagScale');
    expect(c.nagScale).toBe(4.5);
    expect(c.nagTau).toBe(3.0);
    expect(c.nagAlpha).toBe(0.6);
  });

  it('leaves the strength untouched for a non-NAG image', () => {
    const c = nagApp('zimage', 'Z-Image-Turbo');
    c.nagScale = 2.0;
    c.selectedImageMeta = { nag_scale: null, model_key: 'm1' };
    c.adoptField('nagScale');
    expect(c.nagScale).toBe(2.0);
  });
});

describe('NAG state persists across reloads', () => {
  it('nagScale is a persisted scalar', () => {
    expect(window.app().nagScale).toBe(3.0);  // default
    const c = nagApp('zimage');
    c.prompt = 'p';
    // _persistUiState reads it; the scalar list drives both save and restore.
    c.nagScale = 4.0;
    c._persistUiState(true);
    const saved = JSON.parse(localStorage.getItem('diffusers-ui:app-state'));
    expect(saved.nagScale).toBe(4.0);
  });
});

/* ── markup (real index.html) ──────────────────────────────────────────── */

describe('index.html NAG markup', () => {
  const html = readFileSync(path.resolve(process.cwd(), 'frontend', 'index.html'), 'utf8');

  it('shows the negative-prompt block for nag bases even at CFG 0', () => {
    const at = html.indexOf('x-model="negativePrompt"');
    if (at === -1) throw new Error('negative prompt textarea not found');
    // diffusers-ui-2xi.3 prepended a negativePrompt capability gate to this
    // x-show — the nag-visibility clause must survive it.
    const open = html.lastIndexOf(
      'x-show="genCaps().negativePrompt && (cfg !== 0 || nagControlsVisible())"', at);
    expect(open).toBeGreaterThan(-1);
  });

  it('relabels the negative prompt with a NAG badge when NAG owns it', () => {
    expect(html).toContain("nagControlsVisible() ? 'Negative Prompt (NAG)' : 'Negative Prompt'");
  });

  it('gates the NAG Strength input on nagControlsVisible()', () => {
    const at = html.indexOf('x-model.number="nagScale"');
    if (at === -1) throw new Error('nagScale input not found');
    const block = html.slice(at - 400, at + 200);
    expect(block).toContain('x-show="nagControlsVisible()"');
    expect(block).toContain('min="1"');
    expect(block).toContain('max="10"');
    expect(block).toContain('step="0.25"');
  });

  it('gates the info-overlay NAG row on the recorded value, not the capability', () => {
    const at = html.indexOf("<span class=\"info-label\">NAG</span>");
    if (at === -1) throw new Error('NAG info row not found');
    const open = html.lastIndexOf('<div class="info-row"', at);
    const rowTag = html.slice(open, at);
    expect(rowTag).toContain('x-show="selectedImageMeta?.nag_scale > 1"');
    expect(rowTag).not.toContain('imageCaps');
  });
});

afterAll(() => window.setBaseSpecs(null));
