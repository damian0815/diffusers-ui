import { describe, it, expect, beforeEach, afterEach, afterAll, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import './persist.js';
import './bases.js';
import './app.js';

const APP_STATE_KEY = 'diffusers-ui:app-state';

function readIndexHtml() {
  return readFileSync(path.resolve(process.cwd(), 'frontend', 'index.html'), 'utf8');
}

function generateRowHtml() {
  const html = readIndexHtml();
  const start = html.indexOf('<div class="row generate-row">');
  if (start === -1) throw new Error('generate-row block not found in index.html');
  const tag = /<div\b|<\/div>/g;
  tag.lastIndex = start;
  let m, depth = 0;
  while ((m = tag.exec(html))) {
    depth += m[0] === '</div>' ? -1 : 1;
    if (depth === 0) return html.slice(start, tag.lastIndex);
  }
  throw new Error('unbalanced <div> in generate-row block');
}

describe('generate priority unit tests', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it('defaults to priority 1 and clamps invalid or <1 values to 1', () => {
    const c = window.app();
    expect(c.priority).toBe(1);
    expect(c._priorityValue()).toBe(1);

    c.priority = 0;
    expect(c._priorityValue()).toBe(1);
    c.priority = -5;
    expect(c._priorityValue()).toBe(1);
    c.priority = '';
    expect(c._priorityValue()).toBe(1);
    c.priority = '3';
    expect(c._priorityValue()).toBe(3);
  });

  it('builds enqueue body with stated priority (+0) and stated priority + 1', () => {
    const c = window.app();
    c.modelKey = 'm1';
    c.targetBoardId = 'b1';

    expect(c._buildEnqueueBody(0).batch.priority).toBe(1);
    expect(c._buildEnqueueBody(1).batch.priority).toBe(2);

    c.priority = 4;
    expect(c._buildEnqueueBody(0).batch.priority).toBe(4);
    expect(c._buildEnqueueBody(1).batch.priority).toBe(5);
  });

  it('persists and restores priority, clamping corrupt values to 1', () => {
    const c = window.app();
    c.priority = 3;
    c._persistUiState(true);

    const c2 = window.app();
    c2._restoreUiState();
    expect(c2.priority).toBe(3);

    localStorage.setItem(APP_STATE_KEY, JSON.stringify({ priority: 0 }));
    const c3 = window.app();
    c3._restoreUiState();
    expect(c3.priority).toBe(1);
  });
});

const tick = (ms = 30) => new Promise(r => setTimeout(r, ms));

describe('generate-row priority integration', () => {
  let hostEl = null;
  let origFetch = null;

  beforeEach(() => {
    localStorage.clear();
    origFetch = globalThis.fetch;
  });

  afterEach(() => {
    globalThis.fetch = origFetch;
  });

  afterAll(() => window.Alpine?.stopObservingMutations?.());

  async function mount() {
    if (!window.__priorityAlpineLoaded) {
      for (const dim of ['offsetWidth', 'offsetHeight']) {
        Object.defineProperty(window.HTMLElement.prototype, dim, {
          configurable: true, get() { return 100; },
        });
      }
      document.body.innerHTML = '';
      await import('./vendor/alpine.min.js');
      await tick(30);
      window.__priorityAlpineLoaded = true;
    }

    window.priorityHost = function priorityHost() {
      const c = window.app();
      c.init = () => {};
      c.modelKey = 'm1';
      c.targetBoardId = 'b1';
      return c;
    };

    document.body.innerHTML = '';
    hostEl = document.createElement('div');
    hostEl.setAttribute('x-data', 'priorityHost()');
    hostEl.innerHTML = generateRowHtml();
    document.body.appendChild(hostEl);
    await window.Alpine.initTree(hostEl);
    await tick(30);
  }

  it('removes the separate enqueue-in-front button and leaves only the priority input', async () => {
    await mount();
    expect(hostEl.querySelector('.generate-priority')).toBeNull();
    expect(hostEl.querySelector('.prepend-stack')).toBeNull();
    expect(hostEl.textContent).not.toContain('⏫');

    const input = hostEl.querySelector('input.priority-input');
    expect(input).not.toBeNull();
    expect(input.getAttribute('min')).toBe('1');
    expect(input.value).toBe('1');
  });

  it('enqueues at stated priority on click and Cmd+Enter, and stated + 1 on Cmd+Shift+Enter', async () => {
    await mount();
    const sentPriorities = [];
    globalThis.fetch = vi.fn(async (_url, opts) => {
      const parsed = JSON.parse(opts.body);
      sentPriorities.push(parsed.batch.priority);
      return {
        ok: true,
        json: async () => ({ items: [{ item_id: sentPriorities.length }] }),
      };
    });

    const data = window.Alpine.$data(hostEl);
    data.setupKeyboardShortcuts();

    // Default priority 1: Generate button → 1
    hostEl.querySelector('button.btn-primary').click();
    await tick(30);
    expect(sentPriorities).toEqual([1]);

    // Cmd+Enter → 1
    document.dispatchEvent(new window.KeyboardEvent('keydown', {
      key: 'Enter', metaKey: true, bubbles: true, cancelable: true,
    }));
    await tick(30);
    expect(sentPriorities).toEqual([1, 1]);

    // Cmd+Shift+Enter → 2
    document.dispatchEvent(new window.KeyboardEvent('keydown', {
      key: 'Enter', metaKey: true, shiftKey: true, bubbles: true, cancelable: true,
    }));
    await tick(30);
    expect(sentPriorities).toEqual([1, 1, 2]);

    // Change priority input to 4
    const input = hostEl.querySelector('input.priority-input');
    input.value = '4';
    input.dispatchEvent(new window.Event('input', { bubbles: true }));
    await tick(30);
    expect(data.priority).toBe(4);

    // Cmd+Enter → 4
    document.dispatchEvent(new window.KeyboardEvent('keydown', {
      key: 'Enter', metaKey: true, bubbles: true, cancelable: true,
    }));
    await tick(30);
    expect(sentPriorities).toEqual([1, 1, 2, 4]);

    // Cmd+Shift+Enter → 5
    document.dispatchEvent(new window.KeyboardEvent('keydown', {
      key: 'Enter', metaKey: true, shiftKey: true, bubbles: true, cancelable: true,
    }));
    await tick(30);
    expect(sentPriorities).toEqual([1, 1, 2, 4, 5]);
  });
});
