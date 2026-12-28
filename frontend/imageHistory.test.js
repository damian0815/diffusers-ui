import { describe, it, expect, beforeEach, afterAll, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import './persist.js';
import './bases.js';
import './app.js';

function readIndexHtml() {
  return readFileSync(path.resolve(process.cwd(), 'frontend', 'index.html'), 'utf8');
}

function adoptBarHtml() {
  const html = readIndexHtml();
  const start = html.indexOf('<div id="adopt-bar"');
  if (start === -1) throw new Error('adopt-bar not found in index.html');
  const tag = /<div\b|<\/div>/g;
  tag.lastIndex = start;
  let m, depth = 0;
  while ((m = tag.exec(html))) {
    depth += m[0] === '</div>' ? -1 : 1;
    if (depth === 0) return html.slice(start, tag.lastIndex);
  }
  throw new Error('unbalanced <div> in adopt-bar');
}

describe('image view history unit tests', () => {
  let c;

  beforeEach(() => {
    localStorage.clear();
    c = window.app();
    c._loadImageMeta = vi.fn();
    c._refreshDisplay = vi.fn();
  });

  it('records viewed images, deduplicates consecutive selections, and navigates back/forward', () => {
    expect(c.canGoBack()).toBe(false);
    expect(c.canGoForward()).toBe(false);

    c.selectImageFromEvent({ detail: { imageName: 'a.png' } });
    c.selectImageFromEvent({ detail: { imageName: 'a.png' } }); // consecutive duplicate ignored
    c.selectImageFromEvent({ detail: { imageName: 'b.png' } });
    c.selectImageFromEvent({ detail: { imageName: 'c.png' } });

    expect(c._viewHistory).toEqual(['a.png', 'b.png', 'c.png']);
    expect(c._viewHistoryIdx).toBe(2);
    expect(c.canGoBack()).toBe(true);
    expect(c.canGoForward()).toBe(false);

    const dispatched = [];
    const onSelect = (e) => dispatched.push(e.detail);
    window.addEventListener('select-image', onSelect);

    c.goBack();
    expect(c.selectedImageName).toBe('b.png');
    expect(c._viewHistoryIdx).toBe(1);
    expect(c.canGoBack()).toBe(true);
    expect(c.canGoForward()).toBe(true);
    expect(dispatched.at(-1)).toEqual({ imageName: 'b.png', fromHistory: true });

    // A fromHistory event must not re-push onto the stack
    c.selectImageFromEvent({ detail: { imageName: 'b.png', fromHistory: true } });
    expect(c._viewHistory).toEqual(['a.png', 'b.png', 'c.png']);
    expect(c._viewHistoryIdx).toBe(1);

    c.goBack();
    expect(c.selectedImageName).toBe('a.png');
    expect(c.canGoBack()).toBe(false);
    expect(c.canGoForward()).toBe(true);

    c.goForward();
    expect(c.selectedImageName).toBe('b.png');
    expect(c.canGoBack()).toBe(true);
    expect(c.canGoForward()).toBe(true);

    window.removeEventListener('select-image', onSelect);
  });

  it('truncates forward history when viewing a new image after going back', () => {
    c.selectImageFromEvent({ detail: { imageName: 'a.png' } });
    c.selectImageFromEvent({ detail: { imageName: 'b.png' } });
    c.selectImageFromEvent({ detail: { imageName: 'c.png' } });
    c.goBack(); // at b.png
    expect(c.canGoForward()).toBe(true);

    c.selectImageFromEvent({ detail: { imageName: 'd.png' } });
    expect(c._viewHistory).toEqual(['a.png', 'b.png', 'd.png']);
    expect(c._viewHistoryIdx).toBe(2);
    expect(c.canGoForward()).toBe(false);
  });

  it('removes deleted images from history and collapses adjacent duplicates', () => {
    c.selectImageFromEvent({ detail: { imageName: 'a.png' } });
    c.selectImageFromEvent({ detail: { imageName: 'b.png' } });
    c.selectImageFromEvent({ detail: { imageName: 'a.png' } });
    c.selectImageFromEvent({ detail: { imageName: 'c.png' } });
    expect(c._viewHistory).toEqual(['a.png', 'b.png', 'a.png', 'c.png']);

    c._removeFromViewHistory('b.png');
    expect(c._viewHistory).toEqual(['a.png', 'c.png']);
    expect(c._viewHistoryIdx).toBe(1);

    c._removeFromViewHistory('c.png');
    expect(c._viewHistory).toEqual(['a.png']);
    expect(c._viewHistoryIdx).toBe(0);
  });

  it('persists view history to localStorage, restores it across reloads, and clears it', () => {
    c.selectImageFromEvent({ detail: { imageName: 'a.png' } });
    c.selectImageFromEvent({ detail: { imageName: 'b.png' } });
    c.goBack(); // index 0
    c._persistViewHistory(true);

    const c2 = window.app();
    c2._restoreUiState();
    expect(c2._viewHistory).toEqual(['a.png', 'b.png']);
    expect(c2._viewHistoryIdx).toBe(0);
    expect(c2.canGoBack()).toBe(false);
    expect(c2.canGoForward()).toBe(true);

    c2.clearViewHistory();
    expect(c2._viewHistory).toEqual([]);
    expect(c2._viewHistoryIdx).toBe(-1);

    const c3 = window.app();
    c3._restoreUiState();
    expect(c3._viewHistory).toEqual([]);
    expect(c3._viewHistoryIdx).toBe(-1);
  });
});

const tick = (ms = 30) => new Promise(r => setTimeout(r, ms));

describe('image view history integration (#adopt-bar + keyboard shortcuts)', () => {
  let hostEl = null;

  afterAll(() => window.Alpine?.stopObservingMutations?.());

  async function mount() {
    if (!window.__historyAlpineLoaded) {
      for (const dim of ['offsetWidth', 'offsetHeight']) {
        Object.defineProperty(window.HTMLElement.prototype, dim, {
          configurable: true, get() { return 100; },
        });
      }
      document.body.innerHTML = '';
      await import('./vendor/alpine.min.js');
      await tick(30);
      window.__historyAlpineLoaded = true;
    }

    window.historyHost = function historyHost() {
      const c = window.app();
      c.init = () => {};
      c._loadImageMeta = vi.fn();
      c._refreshDisplay = vi.fn();
      return c;
    };

    document.body.innerHTML = '';
    hostEl = document.createElement('div');
    hostEl.setAttribute('x-data', 'historyHost()');
    hostEl.innerHTML = adoptBarHtml();
    document.body.appendChild(hostEl);
    await window.Alpine.initTree(hostEl);
    await tick(30);
  }

  it('enables back/forward buttons and responds to clicks and [ / ] / Alt+Arrows', async () => {
    await mount();
    const data = window.Alpine.$data(hostEl);
    data.setupKeyboardShortcuts();

    const [backBtn, fwdBtn] = hostEl.querySelectorAll('.history-nav-btn');
    expect(backBtn.disabled).toBe(true);
    expect(fwdBtn.disabled).toBe(true);

    data.selectImageFromEvent({ detail: { imageName: 'img1.png' } });
    data.selectImageFromEvent({ detail: { imageName: 'img2.png' } });
    await tick(30);

    expect(backBtn.disabled).toBe(false);
    expect(fwdBtn.disabled).toBe(true);

    // Click Back
    backBtn.click();
    await tick(30);
    expect(data.selectedImageName).toBe('img1.png');
    expect(backBtn.disabled).toBe(true);
    expect(fwdBtn.disabled).toBe(false);

    // Click Forward
    fwdBtn.click();
    await tick(30);
    expect(data.selectedImageName).toBe('img2.png');

    // Keyboard '[' goes back, ']' goes forward
    document.dispatchEvent(new window.KeyboardEvent('keydown', { key: '[', bubbles: true, cancelable: true }));
    await tick(20);
    expect(data.selectedImageName).toBe('img1.png');

    document.dispatchEvent(new window.KeyboardEvent('keydown', { key: ']', bubbles: true, cancelable: true }));
    await tick(20);
    expect(data.selectedImageName).toBe('img2.png');

    // Alt+ArrowLeft goes back, Alt+ArrowRight goes forward
    document.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'ArrowLeft', altKey: true, bubbles: true, cancelable: true }));
    await tick(20);
    expect(data.selectedImageName).toBe('img1.png');

    document.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'ArrowRight', altKey: true, bubbles: true, cancelable: true }));
    await tick(20);
    expect(data.selectedImageName).toBe('img2.png');
  });
});
