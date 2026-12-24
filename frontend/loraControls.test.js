/* Tests for the Generate-panel LoRA controls: the editable picker
   (free text → registered LoRA key) and the strength presets/slider/field.
   The markup in index.html is thin glue over these methods. */
import { describe, it, expect, beforeEach } from 'vitest';
import './persist.js';
import './bases.js';
import './app.js';

const LORAS = [
  { key: 'uuid-cartoon', name: 'cartoon', filename: 'cartoon.safetensors' },
  { key: 'uuid-extra', name: 'extra_style', filename: 'extra_style.pt' },
  { key: 'uuid-tokyo', name: 'zzz_tokyo_nights', filename: 'zzz_tokyo_nights.safetensors' },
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
    expect(c.resolveLoraKey('cartoon.safetensors')).toBe('uuid-cartoon');
    expect(c.resolveLoraKey('CARTOON.SAFETENSORS')).toBe('uuid-cartoon');
  });

  it('resolves the bare name with or without the extension', () => {
    expect(c.resolveLoraKey('cartoon')).toBe('uuid-cartoon');
    expect(c.resolveLoraKey('extra_style')).toBe('uuid-extra');
    expect(c.resolveLoraKey('extra_style.pt')).toBe('uuid-extra');
  });

  it('resolves a substring that matches exactly one LoRA', () => {
    expect(c.resolveLoraKey('tokyo')).toBe('uuid-tokyo');
  });

  it('refuses unknown and ambiguous text', () => {
    expect(c.resolveLoraKey('nope')).toBeNull();
    expect(c.resolveLoraKey('cartoon_style')).toBeNull();   // no match at all
    expect(c.resolveLoraKey('_')).toBeNull();               // matches several
    expect(c.resolveLoraKey('   ')).toBeNull();
  });

  it('adds the resolved file at full strength and clears the input', () => {
    c._loraQuery = '  ToKyo ';
    c.addLora(c._loraQuery);
    expect(c.activeLoras).toEqual([{ key: 'uuid-tokyo', strength: 1.0 }]);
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
    expect(c.activeLoras).toEqual([{ key: 'uuid-cartoon', strength: 1.0 }]);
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

describe('Cmd+Enter commit of a focused strength field', () => {
  let c;
  beforeEach(() => { localStorage.clear(); c = loraApp(); });

  function focusedNumber(value, index = '0') {
    const input = document.createElement('input');
    input.type = 'number';
    input.className = 'lora-strength-value';
    input.dataset.loraIndex = index;
    input.value = value;
    document.body.appendChild(input);
    input.focus();
    return input;
  }

  it('pushes the uncommitted field value into state before generating', () => {
    c.addLora('cartoon');
    const input = focusedNumber('0.7');       // typed but never 'change'-d
    expect(c.activeLoras[0].strength).toBe(1);
    c._commitFocusedLoraStrength();
    expect(c.activeLoras[0].strength).toBeCloseTo(0.7);
    input.remove();
  });

  it('still clamps and ignores garbage through the single write path', () => {
    c.addLora('cartoon');
    c.updateLoraStrength(0, '0.6');
    let input = focusedNumber('9');           // out of range → clamped to 2
    c._commitFocusedLoraStrength();
    expect(c.activeLoras[0].strength).toBe(2);
    input.remove();
    input = focusedNumber('');                // cleared mid-edit → keep 2
    c._commitFocusedLoraStrength();
    expect(c.activeLoras[0].strength).toBe(2);
    input.remove();
  });

  it('is a no-op when focus is elsewhere or the row index is stale', () => {
    c.addLora('cartoon');
    c._commitFocusedLoraStrength();           // body focus
    expect(c.activeLoras[0].strength).toBe(1);

    const input = focusedNumber('0.7', '5');  // index past the end of activeLoras
    c._commitFocusedLoraStrength();           // must not throw or mutate
    expect(c.activeLoras[0].strength).toBe(1);
    input.remove();
  });
});
