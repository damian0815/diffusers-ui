/**
 * frontend/galleryBookmarks.test.js — explicit bookmark UI logic
 * (diffusers-ui-z4l.5): dropdown rows, bulk state, PATCH flows.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import './persist.js';
import './gallery.js';

function makeGallery() {
  const g = window.gallery();
  g.$dispatch = () => {};
  g.$nextTick = (fn) => { fn?.(); };
  return g;
}

function jsonResponse(body, ok = true) {
  return Promise.resolve({ ok, json: async () => body });
}

describe('bookmarkRows', () => {
  it('pins the last-viewed row first and keeps its bookmarked flag', () => {
    const g = makeGallery();
    g.lastViewedImage = { image_name: 'a.jpg', bookmarked: true };
    g.bookmarkItems = [{ image_name: 'a.jpg', bookmarked: true }, { image_name: 'b.jpg' }];
    const rows = g.bookmarkRows();
    expect(rows.map(r => r.image_name)).toEqual(['a.jpg', 'b.jpg']);   // no duplicate
    expect(rows[0].isLast).toBe(true);
    expect(rows[0].bookmarked).toBe(true);
    expect(rows[1].isLast).toBeUndefined();
  });

  it('lists only bookmarks when there is no last-viewed image', () => {
    const g = makeGallery();
    g.lastViewedImage = null;
    g.bookmarkItems = [{ image_name: 'c.jpg' }];
    const rows = g.bookmarkRows();
    expect(rows.map(r => r.image_name)).toEqual(['c.jpg']);
    expect(rows[0].isLast).toBeUndefined();
  });

  it('shows the last-viewed row alone when it was un-bookmarked', () => {
    const g = makeGallery();
    g.lastViewedImage = { image_name: 'a.jpg', bookmarked: false };
    g.bookmarkItems = [];
    const rows = g.bookmarkRows();
    expect(rows.map(r => r.image_name)).toEqual(['a.jpg']);
    expect(rows[0].isLast).toBe(true);
  });
});

describe('selectedAllBookmarked', () => {
  function withSelection(bookmarks) {
    const g = makeGallery();
    g.images = Object.keys(bookmarks).map(n => ({ image_name: n, bookmarked: bookmarks[n] }));
    g.selectedImageNames = Object.keys(bookmarks);
    return g;
  }

  it('false for an empty selection', () => {
    const g = makeGallery();
    g.selectedImageNames = [];
    expect(g.selectedAllBookmarked()).toBe(false);
  });

  it('false when only some selected images are bookmarked', () => {
    const g = withSelection({ a: true, b: false });
    expect(g.selectedAllBookmarked()).toBe(false);
  });

  it('true when every selected image is bookmarked', () => {
    const g = withSelection({ a: true, b: true });
    expect(g.selectedAllBookmarked()).toBe(true);
  });
});

describe('toggleBookmarkSelected / toggleBookmark PATCH flow', () => {
  beforeEach(() => {
    global.fetch = vi.fn(() => jsonResponse({ image_name: 'x', bookmarked: true, last_viewed: null, items: [] }));
  });
  afterEach(() => { delete global.fetch; });

  it('bookmarks all when only some were bookmarked — one PATCH per image', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    g.images = [
      { image_name: 'a.jpg', bookmarked: true },
      { image_name: 'b.jpg', bookmarked: false },
    ];
    g.selectedImageNames = ['a.jpg', 'b.jpg'];
    g.ctxMenu = { open: true, x: 0, y: 0 };
    await g.toggleBookmarkSelected();

    const patches = global.fetch.mock.calls
      .map(([url, opts]) => ({ url, method: opts?.method }))
      .filter(c => c.method === 'PATCH');
    expect(patches).toHaveLength(2);
    expect(patches[0].url).toBe('/api/v1/images/i/a.jpg/bookmark?bookmarked=true');
    expect(patches[1].url).toBe('/api/v1/images/i/b.jpg/bookmark?bookmarked=true');
    expect(g.images.every(i => i.bookmarked)).toBe(true);
    expect(g.ctxMenu.open).toBe(false);
    // One bookmark refresh for the whole batch.
    const refreshes = global.fetch.mock.calls.filter(([u]) => u.includes('/bookmarks?'));
    expect(refreshes).toHaveLength(1);
  });

  it('unbookmarks all when every selected image is bookmarked', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    g.images = [
      { image_name: 'a.jpg', bookmarked: true },
      { image_name: 'b.jpg', bookmarked: true },
    ];
    g.selectedImageNames = ['a.jpg', 'b.jpg'];
    global.fetch = vi.fn((url, opts) =>
      opts?.method === 'PATCH'
        ? jsonResponse({ image_name: 'x', bookmarked: false })
        : jsonResponse({ last_viewed: null, items: [] }));
    await g.toggleBookmarkSelected();
    const urls = global.fetch.mock.calls.filter(([, o]) => o?.method === 'PATCH').map(([u]) => u);
    expect(urls).toEqual([
      '/api/v1/images/i/a.jpg/bookmark?bookmarked=false',
      '/api/v1/images/i/b.jpg/bookmark?bookmarked=false',
    ]);
  });

  it('does nothing without a selection', async () => {
    const g = makeGallery();
    g.selectedImageNames = [];
    await g.toggleBookmarkSelected();
    expect(global.fetch).not.toHaveBeenCalled();
  });

  it('toggleBookmark updates the dropdown state after the PATCH', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    g.images = [{ image_name: 'a.jpg', bookmarked: false }];
    global.fetch = vi.fn((url, opts) =>
      opts?.method === 'PATCH'
        ? jsonResponse({ image_name: 'a.jpg', bookmarked: true })
        : jsonResponse({ last_viewed: null, items: [{ image_name: 'a.jpg', bookmarked: true }] }));
    await g.toggleBookmark('a.jpg', true);
    expect(g.images[0].bookmarked).toBe(true);
    expect(g.bookmarkItems.map(b => b.image_name)).toEqual(['a.jpg']);
  });

  it('reverts the optimistic flag when the PATCH throws', async () => {
    const g = makeGallery();
    g.selectedBoardId = 'b1';
    g.images = [{ image_name: 'a.jpg', bookmarked: false }];
    global.fetch = vi.fn((url, opts) =>
      opts?.method === 'PATCH' ? Promise.reject(new Error('offline')) : jsonResponse({ last_viewed: null, items: [] }));
    await g.toggleBookmark('a.jpg', true);
    expect(g.images[0].bookmarked).toBe(false);
  });
});

describe('bookmarkMeta', () => {
  it('renders "#<serial> · <YYYY-MM-DD>" without raw ISO noise', () => {
    const g = makeGallery();
    expect(g.bookmarkMeta({ request_serial_number: 42, created_at: '2026-11-15 10:30:00.123456' }))
      .toBe('#42 · 2026-11-15');
  });

  it('uses em-dash placeholders for missing serial and date', () => {
    const g = makeGallery();
    expect(g.bookmarkMeta({ request_serial_number: null, created_at: null })).toBe('#— · —');
    expect(g.bookmarkMeta(undefined)).toBe('#— · —');
  });
});
