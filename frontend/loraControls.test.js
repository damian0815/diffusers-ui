/* Tests for the Generate-panel LoRA controls: the editable picker
   (free text → installed filename) and the strength presets/slider/field.
   The markup in index.html is thin glue over these methods. */
import { describe, it, expect, beforeEach } from 'vitest';
import './persist.js';
import './bases.js';
import './app.js';

const LORAS = [
  { name: 'cartoon', filename: 'cartoon.safetensors' },
  { name: 'extra_style', filename: 'extra_style.pt' },
  { name: 'zzz_tokyo_nights', filename: 'zzz_tokyo_nights.safetensors' },
];

function loraApp() {
  const c = window.app();
  c.loraEntries = [...LORAS];
  c.activeLoras = [];
  return c;
}

describe('LoRA picker (editable text input)', () => {
  let c;
  beforeEach(() => { localStorage.clear(); c = loraApp(); });

  it('resolves a full filename, in any case', () => {
    expect(c.resolveLoraFile('cartoon.safetensors')).toBe('cartoon.safetensors');
    expect(c.resolveLoraFile('CARTOON.SAFETENSORS')).toBe('cartoon.safetensors');
  });

  it('resolves the bare name with or without the extension', () => {
    expect(c.resolveLoraFile('cartoon')).toBe('cartoon.safetensors');
    expect(c.resolveLoraFile('extra_style')).toBe('extra_style.pt');
    expect(c.resolveLoraFile('extra_style.pt')).toBe('extra_style.pt');
  });

  it('resolves a substring that matches exactly one LoRA', () => {
    expect(c.resolveLoraFile('tokyo')).toBe('zzz_tokyo_nights.safetensors');
  });

  it('refuses unknown and ambiguous text', () => {
    expect(c.resolveLoraFile('nope')).toBeNull();
    expect(c.resolveLoraFile('cartoon_style')).toBeNull();   // no match at all
    expect(c.resolveLoraFile('_')).toBeNull();               // matches several
    expect(c.resolveLoraFile('   ')).toBeNull();
  });

  it('adds the resolved file at full strength and clears the input', () => {
    c._loraQuery = '  ToKyo ';
    c.addLora(c._loraQuery);
    expect(c.activeLoras).toEqual([{ filename: 'zzz_tokyo_nights.safetensors', strength: 1.0 }]);
    expect(c._loraQuery).toBe('');
    expect(c.errorMessage ?? null).toBeNull();
  });

  it('reports an unresolvable name instead of enqueueing a missing file', () => {
    c.addLora('typo.safetensors');
    expect(c.activeLoras).toEqual([]);
    expect(c.errorMessage).toContain('typo.safetensors');
  });

  it('ignores an empty query and a duplicate pick', () => {
    c.addLora('');
    expect(c.errorMessage ?? null).toBeNull();
    c.addLora('cartoon');
    c.addLora('cartoon.safetensors');
    expect(c.activeLoras).toEqual([{ filename: 'cartoon.safetensors', strength: 1.0 }]);
  });
});

describe('LoRA strength presets', () => {
  let c;
  beforeEach(() => {
    localStorage.clear();
    c = loraApp();
    c.addLora('cartoon');
  });

  it('the 0 and 1 presets set exact values', () => {
    c.updateLoraStrength(0, 0);
    expect(c.activeLoras[0].strength).toBe(0);
    c.updateLoraStrength(0, 1);
    expect(c.activeLoras[0].strength).toBe(1);
  });

  it('flags which preset is active', () => {
    expect(c.loraStrengthIs(c.activeLoras[0], 1)).toBe(true);
    expect(c.loraStrengthIs(c.activeLoras[0], 0)).toBe(false);
    c.updateLoraStrength(0, '0.45');
    expect(c.loraStrengthIs(c.activeLoras[0], 0)).toBe(false);
    expect(c.loraStrengthIs(c.activeLoras[0], 1)).toBe(false);
    expect(c.activeLoras[0].strength).toBeCloseTo(0.45);
  });

  it('keeps the typed/slider value inside the control range', () => {
    c.updateLoraStrength(0, '9');
    expect(c.activeLoras[0].strength).toBe(2);
    c.updateLoraStrength(0, -3);
    expect(c.activeLoras[0].strength).toBe(-1);
  });

  it('leaves the value alone when the field is half-typed', () => {
    c.updateLoraStrength(0, '0.6');
    c.updateLoraStrength(0, '');    // cleared mid-edit
    c.updateLoraStrength(0, 'NaN');
    expect(c.activeLoras[0].strength).toBeCloseTo(0.6);
  });
});
