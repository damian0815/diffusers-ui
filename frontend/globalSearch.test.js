import { describe, it, expect, beforeEach, afterEach, afterAll, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import './persist.js';
import './bases.js';
import './boardDropdown.js';
import './gallery.js';

function readIndexHtml() {
  return readFileSync(path.resolve(process.cwd(), 'frontend', 'index.html'), 'utf8');
}

function galleryPanelInnerHtml() {
  const html = readIndexHtml();
  const asideStart = html.indexOf('<aside id="gallery-panel"');
  const start = html.indexOf('<div class="panel-inner">', asideStart);
  if (start === -1) throw new Error('gallery panel-inner not found in index.html');
  const tag = /<div\b|<\/div>/g;
  tag.lastIndex = start;
  let m, depth = 0;
  while ((m = tag.exec(html))) {
    depth += m[0] === '</div>' ? -1 : 1;
    if (depth === 0) return html.slice(start, tag.lastIndex);
  }
  throw new Error('unbalanced <div> in gallery panel-inner');
}

describe('global prompt search unit tests', () => {
  let g;
  let origFetch;

  beforeEach(() => {
    localStorage.clear();
    origFetch = globalThis.fetch;
    g = window.gallery();
    g.$nextTick = (fn) => fn();
    g.$refs = { globalSearchInput: { focus: vi.fn() } };
    g.selectedBoardId = 'b1';
  });

  afterEach(() => {
    globalThis.fetch = origFetch;
  });

  it('toggles into search mode, queries /api/v1/images/search, and exits back to browse', async () => {
    const calls = [];
    globalThis.fetch = vi.fn(async (url) => {
      calls.push(url);
      if (url.startsWith('/api/v1/images/search')) {
        return {
          ok: true,
          json: async () => ({
            total: 2,
            offset: 0,
            limit: 50,
            items: [
              { image_name: 'a.png', prompt: 'sunset beach', board_id: 'b1', board_name: 'Board 1', model_name: 'M1' },
              { image_name: 'b.png', prompt: 'sunset city', board_id: 'b2', board_name: 'Board 2', model_name: 'M2' },
            ],
          }),
        };
      }
      return {
        ok: true,
        json: async () => ({ total: 1, offset: 0, limit: 50, items: [{ image_name: 'browse.png' }] }),
      };
    });

    g.toggleGlobalSearchMode();
    expect(g.mode).toBe('search');
    expect(g.$refs.globalSearchInput.focus).toHaveBeenCalled();
    expect(calls).toEqual([]); // blank query does not fetch

    g.globalSearchQuery = 'sunset';
    g.onGlobalSearchInput();
    await new Promise(r => setTimeout(r, 10));

    expect(calls[0]).toContain('/api/v1/images/search?');
    expect(calls[0]).toContain('q=sunset');
    expect(g.total).toBe(2);
    expect(g.images.map(i => i.image_name)).toEqual(['a.png', 'b.png']);
    expect(g.images[1].board_name).toBe('Board 2');

    // Toggle off returns to browse mode and reloads the current board
    g.toggleGlobalSearchMode();
    await new Promise(r => setTimeout(r, 10));
    expect(g.mode).toBe('browse');
    expect(calls.at(-1)).toContain('/api/v1/images/?board_id=b1');
  });

  it('does not record last-viewed bookmark while in search mode', () => {
    g.mode = 'search';
    g._scheduleLastViewedSave('a.png');
    expect(g._lastViewedSaveTimer).toBeNull();
  });

  it('clears results immediately when query is cleared', () => {
    g.mode = 'search';
    g.images = [{ image_name: 'a.png' }];
    g.total = 1;
    g.globalSearchQuery = '   ';
    g.onGlobalSearchInput();
    expect(g.images).toEqual([]);
    expect(g.total).toBe(0);
    expect(g.hasMore).toBe(false);
  });
});

const tick = (ms = 30) => new Promise(r => setTimeout(r, ms));

describe('global prompt search integration (real index.html gallery sidebar)', () => {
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
    if (!window.__searchAlpineLoaded) {
      for (const dim of ['offsetWidth', 'offsetHeight']) {
        Object.defineProperty(window.HTMLElement.prototype, dim, {
          configurable: true, get() { return 100; },
        });
      }
      document.body.innerHTML = '';
      await import('./vendor/alpine.min.js');
      await tick(30);
      window.__searchAlpineLoaded = true;
    }

    window.searchGalleryHost = function searchGalleryHost() {
      const g = window.gallery();
      g.init = () => {};
      g.selectedBoardId = 'b1';
      g.galleries = [{ board_id: 'b1', board_name: 'Default', image_count: 1 }];
      return g;
    };

    document.body.innerHTML = '';
    hostEl = document.createElement('div');
    hostEl.setAttribute('x-data', 'searchGalleryHost()');
    hostEl.innerHTML = galleryPanelInnerHtml();
    document.body.appendChild(hostEl);
    await window.Alpine.initTree(hostEl);
    await tick(30);
  }

  it('opens global search panel, renders matching thumbnails with board badges, and exits on Escape', async () => {
    globalThis.fetch = vi.fn(async (url) => {
      if (url.startsWith('/api/v1/images/search')) {
        return {
          ok: true,
          json: async () => ({
            total: 1,
            offset: 0,
            limit: 50,
            items: [
              { image_name: 'dragon.png', prompt: 'red dragon', board_id: 'b2', board_name: 'Fantasy', model_name: 'SDXL' },
            ],
          }),
        };
      }
      return {
        ok: true,
        json: async () => ({ total: 0, offset: 0, limit: 50, items: [] }),
      };
    });

    await mount();
    const data = window.Alpine.$data(hostEl);

    const searchBtn = hostEl.querySelector('button[title="Global prompt search"]');
    expect(searchBtn).not.toBeNull();
    searchBtn.click();
    await tick(30);

    expect(data.mode).toBe('search');
    expect(searchBtn.classList.contains('active')).toBe(true);

    const input = hostEl.querySelector('.global-search-config input[type="text"]');
    expect(input).not.toBeNull();
    input.value = 'dragon';
    input.dispatchEvent(new window.Event('input', { bubbles: true }));
    input.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    await tick(40);

    const thumbs = hostEl.querySelectorAll('.thumb-wrapper');
    expect(thumbs).toHaveLength(1);
    expect(thumbs[0].textContent).toContain('Fantasy');

    // Escape in the search input exits back to browse mode
    input.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    await tick(30);
    expect(data.mode).toBe('browse');
  });

  it('renders all 4 sidebar tabs and displays deduplicated newest-first history in the History tab', async () => {
    globalThis.fetch = vi.fn(async () => ({
      ok: true,
      json: async () => ({ total: 0, offset: 0, limit: 50, items: [] }),
    }));

    await mount();
    const data = window.Alpine.$data(hostEl);

    const tabLabels = [...hostEl.querySelectorAll('#gallery-tabs .gallery-tab-btn')]
      .map(b => b.textContent.trim());
    expect(tabLabels).toEqual(['Gallery', 'Search', 'History', 'Compare']);

    // Populate view history with a repeat of a.png (most recent)
    data.historyNames = ['a.png', 'b.png', 'c.png', 'a.png'];

    const historyTab = hostEl.querySelector('button[title="Recently viewed images"]');
    historyTab.click();
    await tick(30);

    expect(data.mode).toBe('history');
    expect(historyTab.classList.contains('active')).toBe(true);
    expect(data.images.map(i => i.image_name)).toEqual(['a.png', 'c.png', 'b.png']);
    expect(hostEl.querySelectorAll('.thumb-wrapper')).toHaveLength(3);

    // Clear button dispatches clear-view-history
    const cleared = vi.fn();
    window.addEventListener('clear-view-history', cleared, { once: true });
    hostEl.querySelector('.history-config .link-btn').click();
    await tick(20);
    expect(cleared).toHaveBeenCalledTimes(1);

    // Switching back to Gallery tab restores browse mode
    hostEl.querySelector('button[title="Browse gallery"]').click();
    await tick(30);
    expect(data.mode).toBe('browse');
  });
});
