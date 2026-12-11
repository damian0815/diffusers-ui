/**
 * frontend/galleryNavigation.test.js — implicit last-viewed bookmark save
 * and jumpToImage/openGallery navigation (diffusers-ui-z4l.4).
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import './persist.js';
import './gallery.js';

// Plain-instance bootstrap: gallery() normally lives inside Alpine, which
// provides $dispatch/$nextTick. Stub them like the component expects.
function makeGallery() {
  const g = window.gallery();
  g.$dispatch = () => {};
  g.$nextTick = (fn) => { fn?.(); };
  return g;
}

function jsonResponse(body, ok = true) {
  return Promise.resolve({ ok, json: async () => body });
}

function page(items, total) {
  return { total, items };
}

function batch(prefix, from, to) {
  // Newest-first page of synthetic image dicts.
  const items = [];
  for (let i = from; i >= to; i--) items.push({ image_name: `${prefix}${i}.jpg` });
  return items;
}

async function flushMicrotasks() {
  for (let i = 0; i < 20; i++) await Promise.resolve();
}

describe('_scheduleLastViewedSave', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    global.fetch = vi.fn(() => jsonResponse({ image_name: 'x.jpg', board_id: 'b1' }));
  });
  afterEach(() => {
    vi.useRealTimers();
    delete global.fetch;
  });

  it('never fetches for a null name', () => {
    const g = makeGallery();
    g._scheduleLastViewedSave(null);
    vi.advanceTimersByTime(1000);
    expect(global.fetch).not.toHaveBeenCalled();
  });

  it('never fetches in compare mode', () => {
    const g = makeGallery();
    g.mode = 'compare';
    g._scheduleLastViewedSave('x.jpg');
    vi.advanceTimersByTime(1000);
    expect(global.fetch).not.toHaveBeenCalled();
  });

  it('debounces rapid selections into one PUT carrying the final name', () => {
    const g = makeGallery();
    g._scheduleLastViewedSave('one.jpg');
    g._scheduleLastViewedSave('two.jpg');
    g._scheduleLastViewedSave('three.jpg');
    expect(global.fetch).not.toHaveBeenCalled();
    vi.advanceTimersByTime(400);
    expect(global.fetch).toHaveBeenCalledTimes(1);
    const [url, opts] = global.fetch.mock.calls[0];
    expect(url).toBe('/api/v1/images/i/three.jpg/last-viewed');
    expect(opts.method).toBe('PUT');
  });

  it('selectImage schedules exactly one save', async () => {
    const g = makeGallery();
    g.selectImage('a.jpg', 0);
    vi.advanceTimersByTime(400);
    expect(global.fetch).toHaveBeenCalledTimes(1);
    expect(g.lastViewedImage).toBeNull(); // response not yet consumed
    await flushMicrotasks();
    expect(g.lastViewedImage).toEqual({ image_name: 'x.jpg', board_id: 'b1' });
  });

  it('swallows network errors silently', async () => {
    const g = makeGallery();
    global.fetch = vi.fn(() => Promise.reject(new Error('offline')));
    g._scheduleLastViewedSave('x.jpg');
    vi.advanceTimersByTime(400);
    await flushMicrotasks();
    expect(g.lastViewedImage).toBeNull();
  });
});

describe('_pickRestoreTarget — server value wins over legacy localStorage', () => {
  it('prefers the server pointer', () => {
    const g = makeGallery();
    expect(g._pickRestoreTarget('server.jpg', { selectedImageName: 'legacy.jpg' })).toBe('server.jpg');
  });

  it('falls back to the legacy blob when the server has no value', () => {
    const g = makeGallery();
    expect(g._pickRestoreTarget(null, { selectedImageName: 'legacy.jpg' })).toBe('legacy.jpg');
  });

  it('returns null when neither exists', () => {
    const g = makeGallery();
    expect(g._pickRestoreTarget(null, null)).toBeNull();
    expect(g._pickRestoreTarget(null, { selectedImageName: null })).toBeNull();
  });
});

describe('jumpToImage', () => {
  beforeEach(() => { vi.useFakeTimers(); });   // swallow the debounce timer
  afterEach(() => { vi.useRealTimers(); delete global.fetch; });

  it('loads pages until the image is found, then selects it in one assignment', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    g.limit = 50;
    global.fetch = vi.fn((url) => {
      if (url.includes('offset=0')) return jsonResponse(page(batch('img', 100, 51), 120));
      if (url.includes('offset=50')) return jsonResponse(page(batch('img', 50, 1), 120));
      throw new Error(`unexpected fetch ${url}`);
    });
    await g.jumpToImage('img5.jpg', { boardId: 'b1' });
    expect(g.images).toHaveLength(100);
    expect(g.images[95].image_name).toBe('img5.jpg');
    expect(g.offset).toBe(100);
    expect(g.hasMore).toBe(true);
    expect(g.selectedImageName).toBe('img5.jpg');
    expect(g.selectedImageNames).toEqual(['img5.jpg']);
    expect(g._isNavigating).toBe(false);
  });

  it('switchBoard resets panel state and switches the board', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    g.images = [{ image_name: 'old.jpg' }];
    global.fetch = vi.fn(() => jsonResponse(page(batch('n', 3, 1), 3)));
    await g.jumpToImage('n2.jpg', { boardId: 'b2', switchBoard: true });
    expect(g.selectedBoardId).toBe('b2');
    expect(g.images.some(i => i.image_name === 'old.jpg')).toBe(false);
    expect(g.selectedImageName).toBe('n2.jpg');
  });

  it('falls back to the first page when the image is gone', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    g.limit = 50;
    global.fetch = vi.fn((url) => {
      if (url.includes('offset=0')) return jsonResponse(page(batch('img', 60, 11), 60));
      return jsonResponse(page(batch('img', 10, 1), 60)); // short last page, no match
    });
    await g.jumpToImage('gone.jpg', { boardId: 'b1' });
    expect(g.images).toHaveLength(50);           // only page 1 kept
    expect(g.offset).toBe(50);
    expect(g.hasMore).toBe(false);               // temp.length (60) !== limit
    expect(g.selectedImageName).toBeNull();
  });

  it('bails out silently when a newer jump superseded it', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    let release;
    const gate = new Promise((res) => { release = res; });
    global.fetch = vi.fn(async () => {
      await gate;
      return jsonResponse(page(batch('a', 50, 1), 500));
    });
    const first = g.jumpToImage('missing.jpg', { boardId: 'b1' });
    // Simulate entering another board while the first page fetch is in flight.
    g._jumpToken += 1;
    g.selectedBoardId = 'b2';
    release();
    await first;
    expect(g.images).toHaveLength(0);            // stale pages never applied
    expect(g.selectedImageName).toBeNull();
    expect(g._isNavigating).not.toBe(false);     // owned by the newer run
  });
});

describe('openGallery', () => {
  beforeEach(() => { vi.useFakeTimers(); });   // swallow the debounce timer
  afterEach(() => { vi.useRealTimers(); delete global.fetch; localStorage.clear(); });

  it('jumps to the server last_viewed image on entry', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    global.fetch = vi.fn((url) => {
      if (url.includes('/bookmarks')) {
        return jsonResponse({ last_viewed: { image_name: 'deep.jpg' }, items: [] });
      }
      return jsonResponse(page([{ image_name: 'deep.jpg' }, { image_name: 'other.jpg' }], 2));
    });
    await g.openGallery('b1');
    expect(g.lastViewedImage).toEqual({ image_name: 'deep.jpg' });
    expect(g.bookmarkItems).toEqual([]);
    expect(g.selectedImageName).toBe('deep.jpg');
  });

  it('falls back to the legacy localStorage blob, then to a plain load', async () => {
    localStorage.setItem('gallery-state:b1', JSON.stringify({ selectedImageName: 'legacy.jpg' }));
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    global.fetch = vi.fn((url) => {
      if (url.includes('/bookmarks')) return jsonResponse({ last_viewed: null, items: [] });
      return jsonResponse(page([{ image_name: 'legacy.jpg' }], 1));
    });
    await g.openGallery('b1');
    expect(g.selectedImageName).toBe('legacy.jpg');
    localStorage.clear();
  });

  it('resets stale bookmark state and loads the first page without a target', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    g.lastViewedImage = { image_name: 'stale.jpg' };
    g.bookmarkItems = [{ image_name: 'stale.jpg' }];
    global.fetch = vi.fn((url) => {
      if (url.includes('/bookmarks')) return jsonResponse({ last_viewed: null, items: [] });
      return jsonResponse(page([{ image_name: 'fresh.jpg' }], 1));
    });
    await g.openGallery('b2');
    expect(g.selectedImageName).toBeNull();
    expect(g.images).toEqual([{ image_name: 'fresh.jpg' }]);
  });
});
