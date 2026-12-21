/* CFG-lock label generalization (diffusers-ui-2xi.6).

   The per-model "No CFG (0)" checkbox must stay truthful for bases whose
   cfg_locked variant row pins a NON-zero value — distilled FLUX.2 Klein
   -4b/-9b bake guidance at 1.0. Pure bases.js logic (the same function
   index.html calls from x-text), plus the registration default. */
import { describe, it, expect, beforeEach } from 'vitest';
import './persist.js';
import './bases.js';

const SPECS = [
  { id: 'flux2_klein', label: 'FLUX.2 Klein', badge_label: 'FLUX.2 Klein',
    name_patterns: ['klein'],
    variant_defaults: [
      { substring: 'base', steps: 50, cfg: 4.0, cfg_locked: false },
      { substring: '4b', steps: 4, cfg: 1.0, cfg_locked: true },
    ],
    capabilities: { ...window.DEFAULT_SD_CAPS, quantization: true } },
  { id: 'zimage', label: 'Z-Image', badge_label: 'Z-Image',
    name_patterns: ['z-image'],
    variant_defaults: [{ substring: 'turbo', steps: 9, cfg: 0.0, cfg_locked: true }],
    capabilities: { ...window.DEFAULT_SD_CAPS } },
];

describe('cfgLockLabelFor / cfgLockedValueFor (2xi.6)', () => {
  beforeEach(() => window.setBaseSpecs(SPECS));

  it('keeps the classic wording for a zero lock', () => {
    expect(window.cfgLockLabelFor('zimage', 'Z-Image-Turbo')).toBe('No CFG (0)');
    expect(window.cfgLockedValueFor('zimage', 'Z-Image-Turbo')).toBe(0);
  });

  it('names the non-zero locked value on distilled Klein', () => {
    expect(window.cfgLockedValueFor('flux2_klein', 'FLUX.2-klein-4B')).toBe(1);
    expect(window.cfgLockLabelFor('flux2_klein', 'FLUX.2-klein-4B'))
      .toBe('CFG locked (1)');
  });

  it('an unlocked row match still labels the lock as zero', () => {
    // "base" matches first and is not cfg_locked → explicit lock ⇒ 0
    expect(window.cfgLockLabelFor('flux2_klein', 'FLUX.2-klein-base-4B'))
      .toBe('No CFG (0)');
  });

  it('no matching row (or unknown base) keeps the historical default', () => {
    expect(window.cfgLockLabelFor('flux2_klein', 'Some Klein Merge')).toBe('No CFG (0)');
    expect(window.cfgLockLabelFor('bogus-base', 'whatever')).toBe('No CFG (0)');
  });

  it('registration default locks the non-zero distilled rows', () => {
    expect(window.defaultCfgLockedForName('FLUX.2-klein-4B', 'black-forest-labs/FLUX.2-klein-4b', 'flux2_klein'))
      .toBe(true);
    expect(window.defaultCfgLockedForName('FLUX.2-klein-base-4B', '', 'flux2_klein'))
      .toBe(false);
    // legacy turbo heuristic keeps working without any base argument
    expect(window.defaultCfgLockedForName('Z-Image-Turbo')).toBe(true);
    expect(window.defaultCfgLockedForName('plain model', '', 'zimage')).toBe(false);
  });
});
