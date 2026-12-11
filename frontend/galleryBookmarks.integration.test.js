import { describe, it, expect, beforeAll, afterAll, beforeEach, afterEach, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';

/* Integration test (diffusers-ui-z4l.6, checklist items 10/11): renders the
   REAL bookmark-dropdown block extracted from index.html under Alpine in
   jsdom, hosted by a real gallery() component instance with a mocked fetch,
   then drives it: open → rows → filter → Enter → jump. Proves the markup's
   wiring to boardDropdown + jumpToImage end-to-end. */

import './persist.js';
import './gallery.js';
import './boardDropdown.js';

function readIndexHtml() {
  return readFileSync(path.resolve(process.cwd(), 'frontend', 'index.html'), 'utf8');
}

function sliceBlock(html, start) {
  const tag = /<div\b|<\/div>/g;
  tag.lastIndex = start;
  let m, depth = 0;
  while ((m = tag.exec(html))) {
    depth += m[0] === '</div>' ? -1 : 1;
    if (depth === 0) return html.slice(start, tag.lastIndex);
  }
  throw new Error('unbalanced <div> starting at ' + start);
}

function realBookmarkBlock() {
  const re = /<div\b[^>]*\bclass="bookmark-dropdown"/g;
  const m = re.exec(readIndexHtml());
  if (!m) throw new Error('bookmark-dropdown block not found in index.html');
  return sliceBlock(readIndexHtml(), m.index);
}

const tick = (ms = 30) => new Promise(r => setTimeout(r, ms));

async function waitFor(fn, capMs = 1500) {
  while (!fn()) {
    capMs -= 20;
    if (capMs <= 0) throw new Error('waitFor timed out');
    await tick(20);
  }
}

const root = () => document.querySelector('.bookmark-dropdown');
const menuEl = () => root().querySelector('.board-dropdown-menu');
const inputEl = () => root().querySelector('.board-dropdown-search input');
const itemEls = () => [...root().querySelectorAll('.board-dropdown-item')];
const highlightedItem = () => itemEls().find(el => el.classList.contains('highlighted'));
const visible = (el) => el.style.display !== 'none';

function pressKey(el, key) {
  el.dispatchEvent(new window.KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
}

const IMGS = {
  deep: { image_name: 'deep.jpg', prompt: 'deep forest lake', bookmarked: true,
          request_serial_number: 7, created_at: '2026-11-01 10:00:00.000000' },
  pinned: { image_name: 'pinned.jpg', prompt: 'pinned nebula', bookmarked: true,
            request_serial_number: 9, created_at: '2026-11-02 10:00:00.000000' },
};

/* GET /bookmarks payload for board b1: deep.jpg is both the last-viewed
   image and an explicit bookmark → the dropdown must show it ONCE. */
function fixture() {
  return {
    lastViewed: { ...IMGS.deep },
    items: [{ ...IMGS.deep }, { ...IMGS.pinned }],
  };
}

function mockFetch() {
  return vi.fn((url, opts) => {
    const u = String(url);
    if (u.includes('/bookmarks?')) {
      const f = fixture();
      return Promise.resolve({ ok: true, json: async () => ({ last_viewed: f.lastViewed, items: f.items }) });
    }
    if (u.includes('/api/v1/images/?')) {
      // Board grid: deep page first (limit-order), target images present.
      return Promise.resolve({
        ok: true,
        json: async () => ({ total: 2, items: [ { ...IMGS.pinned }, { ...IMGS.deep } ] }),
      });
    }
    if (opts?.method === 'PUT') {
      return Promise.resolve({ ok: true, json: async () => ({ ...IMGS.deep, board_id: 'b1' }) });
    }
    throw new Error(`unexpected fetch ${u}`);
  });
}

async function mount(overrides = {}) {
  window.__bmHost = () => {
    const g = window.gallery();
    g.selectedBoardId = 'b1';
    const f = fixture();
    g.lastViewedImage = f.lastViewed;
    g.bookmarkItems = f.items;
    Object.assign(g, overrides);
    return g;
  };

  if (!window.__bmAlpineLoaded) {
    for (const dim of ['offsetWidth', 'offsetHeight']) {
      Object.defineProperty(window.HTMLElement.prototype, dim, { configurable: true, get() { return 100; } });
    }
    window.__scrollCalls = [];
    window.HTMLElement.prototype.scrollIntoView = function () { window.__scrollCalls.push(this); };
    document.body.innerHTML = '';
    await import('./vendor/alpine.min.js');
    await tick(30);
    window.__bmAlpineLoaded = true;
  }

  document.body.innerHTML = '';
  const container = document.createElement('div');
  container.setAttribute('x-data', '__bmHost()');
  container.innerHTML = realBookmarkBlock();
  document.body.appendChild(container);
  await window.Alpine.initTree(container);
  await tick(30);
  return window.Alpine.$data(container);
}

describe('index.html bookmark dropdown (real markup + Alpine + gallery())', () => {
  beforeAll(() => { global.fetch = mockFetch(); });
  afterAll(() => { window.Alpine?.stopObservingMutations?.(); delete global.fetch; });
  afterEach(() => { document.body.innerHTML = ''; });

  it('renders trigger count and pinned last-viewed row without duplicates', async () => {
    const g = await mount();
    expect(root().querySelector('.bookmark-count').textContent).toBe('2');
    root().querySelector('.bookmark-trigger').click();
    await waitFor(() => visible(menuEl()));

    const rows = itemEls();
    // deep.jpg is last-viewed AND bookmarked → once only, pinned first, tagged.
    expect(rows.map(el => el.querySelector('.board-dropdown-item-name').textContent))
      .toEqual(['deep forest lake', 'pinned nebula']);
    expect(rows[0].querySelector('.bookmark-last-tag').style.display).not.toBe('none');
    expect(rows[1].querySelector('.bookmark-last-tag').style.display).toBe('none');
    // meta renders "#serial · YYYY-MM-DD"
    expect(rows[0].querySelector('.bookmark-item-meta').textContent).toBe('#7 · 2026-11-01');

    // highlight starts on the first row (nothing is selected yet)
    expect(highlightedItem()).toBe(rows[0]);
    expect(rows[0].classList.contains('active')).toBe(false);
    expect(g.selectedImageName).toBeNull();
  });

  it('filter narrows by prompt text and empty-state copy switches', async () => {
    await mount();
    root().querySelector('.bookmark-trigger').click();
    await waitFor(() => visible(menuEl()));

    inputEl().value = 'NEBULA';
    inputEl().dispatchEvent(new window.Event('input', { bubbles: true }));
    await tick();
    expect(itemEls().length).toBe(1);

    inputEl().value = 'zzz';
    inputEl().dispatchEvent(new window.Event('input', { bubbles: true }));
    await tick();
    expect(itemEls().length).toBe(0);
    expect(root().querySelector('.board-dropdown-empty').textContent).toBe('No matching bookmarks');

    pressKey(inputEl(), 'Escape');   // clears filter, stays open
    await tick();
    expect(root().querySelector('.board-dropdown-empty').textContent).toBe('No bookmarks yet');
    expect(itemEls().length).toBe(2);
    pressKey(inputEl(), 'Escape');   // closes
    await waitFor(() => !visible(menuEl()));
  });

  it('Enter on the highlighted row jumps: loads pages, selects, scrolls', async () => {
    const g = await mount();
    root().querySelector('.bookmark-trigger').click();
    await waitFor(() => visible(menuEl()));

    // Move highlight to pinned.jpg, select with Enter.
    pressKey(inputEl(), 'ArrowDown');
    await tick();
    expect(highlightedItem().textContent).toContain('pinned nebula');
    pressKey(inputEl(), 'Enter');
    await waitFor(() => !visible(menuEl()));

    // jumpToBookmark → jumpToImage on board b1 → selectImage(pinned.jpg).
    expect(g.selectedImageName).toBe('pinned.jpg');
    expect(g.images.map(i => i.image_name)).toEqual(['pinned.jpg', 'deep.jpg']);
    expect(g.mode).toBe('browse');
  });

  it('row click also jumps and marks the active row via keyOf', async () => {
    const g = await mount();
    root().querySelector('.bookmark-trigger').click();
    await waitFor(() => visible(menuEl()));

    itemEls()[0].click();       // deep.jpg row
    await waitFor(() => !visible(menuEl()));
    expect(g.selectedImageName).toBe('deep.jpg');
    // Reopen: the clicked row is now the active one.
    root().querySelector('.bookmark-trigger').click();
    await waitFor(() => visible(menuEl()));
    expect(highlightedItem().classList.contains('active')).toBe(true);
  });
});

describe('bookmark dropdown with no bookmarks at all', () => {
  beforeAll(() => {
    global.fetch = vi.fn((url) => {
      if (String(url).includes('/bookmarks?')) {
        return Promise.resolve({ ok: true, json: async () => ({ last_viewed: null, items: [] }) });
      }
      return Promise.resolve({ ok: true, json: async () => ({ total: 0, items: [] }) });
    });
  });
  afterAll(() => { delete global.fetch; });

  it('shows the empty state and zero count', async () => {
    await mount({ lastViewedImage: null, bookmarkItems: [] });
    expect(root().querySelector('.bookmark-count').textContent).toBe('0');
    root().querySelector('.bookmark-trigger').click();
    await waitFor(() => visible(menuEl()));
    expect(itemEls().length).toBe(0);
    expect(root().querySelector('.board-dropdown-empty').textContent).toBe('No bookmarks yet');
  });
});
