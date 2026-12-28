import { describe, it, expect, afterAll } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import './persist.js';
import './bases.js';
import './app.js';

/* Integration test: renders the REAL LoRA block extracted from index.html
   under Alpine (jsdom) and drives it — type → Add → presets → typed strength.
   Catches markup regressions the unit tests can't see (x-model bindings, the
   datalist loop, the preset buttons' wiring). */

const LORAS = [
  { key: 'uuid-cartoon', name: 'cartoon', filename: 'cartoon.safetensors' },
  { key: 'uuid-extra', name: 'extra_style', filename: 'extra_style.pt' },
  { key: 'uuid-tokyo', name: 'zzz_tokyo_nights', filename: 'zzz_tokyo_nights.safetensors' },
];

function readIndexHtml() {
  return readFileSync(path.resolve(process.cwd(), 'frontend', 'index.html'), 'utf8');
}

// The `<div class="lora-section">…</div>` subtree (balanced <div> counter).
function loraSectionHtml() {
  const html = readIndexHtml();
  const start = html.indexOf('<div class="lora-section"');
  if (start === -1) throw new Error('lora-section block not found in index.html');
  const tag = /<div\b|<\/div>/g;
  tag.lastIndex = start;
  let m, depth = 0;
  while ((m = tag.exec(html))) {
    depth += m[0] === '</div>' ? -1 : 1;
    if (depth === 0) return html.slice(start, tag.lastIndex);
  }
  throw new Error('unbalanced <div> in the lora-section block');
}

const tick = (ms = 30) => new Promise(r => setTimeout(r, ms));

let hostEl = null;

async function mount() {
  if (!window.__loraAlpineLoaded) {
    // jsdom reports every element as 0×0; give Alpine real dimensions so
    // x-show/@click behave like a browser.
    for (const dim of ['offsetWidth', 'offsetHeight']) {
      Object.defineProperty(window.HTMLElement.prototype, dim, {
        configurable: true, get() { return 100; },
      });
    }
    document.body.innerHTML = '';
    await import('./vendor/alpine.min.js');
    await tick(30);
    window.__loraAlpineLoaded = true;
  }

  window.loraHost = function loraHost() {
    const c = window.app();               // the real component: methods + state
    c.init = () => {};                    // Alpine auto-runs init(): no fetches/timers here
    c.loraEntries = [...LORAS];
    c.activeLoras = [];
    c.genCaps = () => ({ loras: true });  // capability gate is not under test here
    return c;
  };

  document.body.innerHTML = '';
  hostEl = document.createElement('div');
  hostEl.setAttribute('x-data', 'loraHost()');
  hostEl.innerHTML = loraSectionHtml();
  document.body.appendChild(hostEl);
  await window.Alpine.initTree(hostEl);
  await tick(30);
}

const state = () => window.Alpine.$data(hostEl);
const pickEl = () => hostEl.querySelector('input.lora-pick');
const addBtn = () => [...hostEl.querySelectorAll('button')].find(b => b.textContent.trim() === 'Add');
const itemEls = () => [...hostEl.querySelectorAll('.lora-item')];
const presetBtn = (item, label) =>
  [...item.querySelectorAll('.lora-item-row button')].find(b => b.textContent.trim() === label);
const numberEl = (item) => item.querySelector('input.lora-strength-value');
const rangeEl = (item) => item.querySelector('input[type="range"]');

function typeInto(el, value) {
  el.value = value;
  el.dispatchEvent(new window.Event('input', { bubbles: true }));
}

function pressEnter(el) {
  el.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
}

describe('LoRA block in index.html', () => {
  afterAll(() => window.Alpine?.stopObservingMutations?.());

  it('uses an editable text input backed by a datalist of registered LoRAs', async () => {
    await mount();
    const input = pickEl();
    expect(input.getAttribute('type')).toBe('text');
    expect(input.getAttribute('list')).toBe('lora-files');
    const options = [...hostEl.querySelectorAll('#lora-files option')];
    expect(options.map(o => o.value)).toEqual(LORAS.map(l => l.name));
    expect(hostEl.querySelector('select')).toBeNull();   // no leftover dropdown
  });

  it('types a name, adds the resolved LoRA at strength 1', async () => {
    await mount();
    expect(addBtn().disabled).toBe(true);
    typeInto(pickEl(), 'cartoon');
    await tick(30);                         // let the :disabled binding catch up
    expect(state()._loraQuery).toBe('cartoon');
    expect(addBtn().disabled).toBe(false);
    addBtn().click();
    await tick(30);
    expect(state().activeLoras).toEqual([{ key: 'uuid-cartoon', strength: 1 }]);
    expect(pickEl().value).toBe('');                     // picker resets
    expect(itemEls()).toHaveLength(1);
    expect(itemEls()[0].querySelector('.lora-item-name').textContent).toBe('cartoon');
    expect(numberEl(itemEls()[0]).value).toBe('1');
    expect(presetBtn(itemEls()[0], '1').classList.contains('active')).toBe(true);
    expect(presetBtn(itemEls()[0], '0').classList.contains('active')).toBe(false);
  });

  it('Enter in the input adds a unique-substring match', async () => {
    await mount();
    typeInto(pickEl(), 'tokyo');
    pressEnter(pickEl());
    await tick(30);
    expect(state().activeLoras.map(l => l.key)).toEqual(['uuid-tokyo']);
    expect(itemEls()).toHaveLength(1);
  });

  it('an unresolvable name is refused with an error, not enqueued', async () => {
    await mount();
    typeInto(pickEl(), 'does_not_exist');
    await tick(30);
    addBtn().click();
    await tick(30);
    expect(state().activeLoras).toEqual([]);
    expect(state().errorMessage).toContain('does_not_exist');
    expect(itemEls()).toHaveLength(0);
  });

  it('the 0/1 presets drive slider, number field and state together', async () => {
    await mount();
    state().addLora('cartoon');
    await tick(30);
    const item = itemEls()[0];

    presetBtn(item, '0').click();
    await tick(30);
    expect(state().activeLoras[0].strength).toBe(0);
    expect(item.classList.contains('is-off')).toBe(true);
    expect(rangeEl(item).value).toBe('0');
    expect(numberEl(item).value).toBe('0');
    expect(presetBtn(item, '0').classList.contains('active')).toBe(true);

    presetBtn(item, '1').click();
    await tick(30);
    expect(state().activeLoras[0].strength).toBe(1);
    expect(item.classList.contains('is-off')).toBe(false);
    expect(presetBtn(item, '1').classList.contains('active')).toBe(true);
    expect(presetBtn(item, '0').classList.contains('active')).toBe(false);
  });

  it('slider drags and typed values land in state; the ✕ removes the row', async () => {
    await mount();
    state().addLora('cartoon');
    await tick(30);
    const item = itemEls()[0];

    typeInto(rangeEl(item), '0.45');
    await tick(30);
    expect(state().activeLoras[0].strength).toBeCloseTo(0.45);

    const num = numberEl(item);
    num.value = '1.35';
    num.dispatchEvent(new window.Event('change', { bubbles: true }));
    await tick(30);
    expect(state().activeLoras[0].strength).toBeCloseTo(1.35);

    item.querySelector('.lora-item-head button').click();
    await tick(30);
    expect(state().activeLoras).toEqual([]);
    expect(itemEls()).toHaveLength(0);
  });

  it('Cmd+Enter commits a freshly typed strength before generating', async () => {
    await mount();
    state().addLora('cartoon');
    await tick(30);
    const num = numberEl(itemEls()[0]);
    expect(num.getAttribute('data-lora-index')).toBe('0');   // markup binding

    state().setupKeyboardShortcuts();                        // the real document handler
    const calls = [];
    state().generate = (priorityOffset) => calls.push(priorityOffset);

    num.focus();
    num.value = '0.7';                                       // dirty — no blur, no change
    expect(state().activeLoras[0].strength).toBe(1);

    num.dispatchEvent(new window.KeyboardEvent('keydown',
      { key: 'Enter', metaKey: true, bubbles: true, cancelable: true }));
    await tick(30);
    expect(state().activeLoras[0].strength).toBeCloseTo(0.7); // committed before generate
    expect(calls).toEqual([0]);                               // plain Cmd+Enter → stated priority (+0)

    num.dispatchEvent(new window.KeyboardEvent('keydown',
      { key: 'Enter', metaKey: true, shiftKey: true, bubbles: true, cancelable: true }));
    expect(calls).toEqual([0, 1]);                            // Cmd+Shift+Enter → stated priority + 1
  });
});
