import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';

/* Markup test for the gallery info overlay (diffusers-ui-mlw).

   These are assertions on the REAL index.html rows rather than an Alpine
   render: the thing under test is which `x-show` gate a row carries, and a
   render would only re-state the gate in the expectation. What it does catch is
   the drift that actually happened once — the Sampler row gained the
   `schedulerSwap` gate and the Prediction Type row did not. */

const GATE = 'x-show="imageCaps(selectedImageMeta).schedulerSwap"';

function infoRow(html, label) {
  const needle = `<span class="info-label">${label}</span>`;
  const at = html.indexOf(needle);
  if (at === -1) throw new Error(`info row "${label}" not found in index.html`);
  const open = html.lastIndexOf('<div class="info-row"', at);
  if (open === -1) throw new Error(`no .info-row ancestor for "${label}"`);
  const end = html.indexOf('>', open);
  return html.slice(open, end + 1);
}

describe('index.html gallery info overlay', () => {
  const html = readFileSync(path.resolve(process.cwd(), 'frontend', 'index.html'), 'utf8');

  it('gates the Sampler row on the image base schedulerSwap', () => {
    expect(infoRow(html, 'Sampler')).toContain(GATE);
  });

  it('gates the Prediction Type row the same way (both are ignored without a swap)', () => {
    expect(infoRow(html, 'Prediction Type')).toContain(GATE);
  });

  it('keeps the rows that ARE meaningful on swap-less bases ungated', () => {
    // CFG / Steps / Seed describe every render; only the settings the worker
    // ignores for a base may disappear.
    for (const label of ['CFG', 'Steps', 'Seed']) {
      expect(infoRow(html, label)).not.toContain('x-show=');
    }
  });
});
