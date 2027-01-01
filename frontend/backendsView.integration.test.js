import { describe, it, expect, afterAll } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import './persist.js';
import './bases.js';
import './app.js';

/* Integration test: mounts the real #backends-view markup from index.html under
   Alpine (jsdom) and applies pool status snapshots with null/partial GPU and
   activity payloads to ensure Alpine expression evaluation never throws. */

function backendsViewHtml() {
  const html = readFileSync(path.resolve(process.cwd(), 'frontend', 'index.html'), 'utf8');
  const start = html.indexOf('<div id="backends-view"');
  const end = html.indexOf('</div><!-- /#backends-view -->');
  if (start === -1 || end === -1) {
    throw new Error('#backends-view not found in index.html');
  }
  return html.slice(start, end + '</div>'.length);
}

const tick = (ms = 30) => new Promise(r => setTimeout(r, ms));

let hostEl = null;

async function mount(backends) {
  if (!window.__backendsViewAlpineLoaded) {
    document.body.innerHTML = '';
    await import('./vendor/alpine.min.js');
    await tick(30);
    window.__backendsViewAlpineLoaded = true;
  }

  window.backendsViewHost = function backendsViewHost() {
    const c = window.app();
    c.init = () => {};
    c.activeTab = 'backends';
    c.thinClient = true;
    c._applyPoolStatus({
      all_unavailable: false,
      retry_in_s: 0,
      enabled_count: backends.filter(b => b.enabled).length,
      total_count: backends.length,
      active_backend_id: null,
      backends,
    });
    return c;
  };

  document.body.innerHTML = '';
  hostEl = document.createElement('div');
  hostEl.setAttribute('x-data', 'backendsViewHost()');
  hostEl.innerHTML = backendsViewHtml();
  document.body.appendChild(hostEl);
  await window.Alpine.initTree(hostEl);
  await tick(30);
}

describe('#backends-view in index.html (Alpine integration)', () => {
  afterAll(() => window.Alpine?.stopObservingMutations?.());

  it('renders a backend with null gpu and null activity without throwing', async () => {
    const errors = [];
    const onError = (e) => errors.push(e.error || e.message);
    window.addEventListener('error', onError);
    try {
      await mount([
        {
          id: 'b1',
          name: 'Offline Node',
          url: 'http://127.0.0.1:8766',
          enabled: true,
          status: 'unreachable',
          cooldown_remaining_s: 12.2,
          gpu: null,
          activity: null,
          loaded_model_key: null,
          has_token: false,
          last_error: 'connection refused',
        },
      ]);

      expect(errors).toEqual([]);
      const vramPill = hostEl.querySelector('.stat-pill.vram');
      expect(vramPill).not.toBeNull();
      expect(vramPill.textContent).toBe('');
      expect(vramPill.style.display).toBe('none');
    } finally {
      window.removeEventListener('error', onError);
    }
  });

  it('formats GPU name and VRAM when gpu info is present', async () => {
    const errors = [];
    const onError = (e) => errors.push(e.error || e.message);
    window.addEventListener('error', onError);
    try {
      await mount([
        {
          id: 'b2',
          name: 'RTX 4090',
          url: 'http://127.0.0.1:8766',
          enabled: true,
          status: 'ready',
          cooldown_remaining_s: 0,
          gpu: {
            gpu_name: 'NVIDIA RTX 4090',
            free_vram_bytes: 20_400_000_000,
            total_vram_bytes: 24_000_000_000,
          },
          activity: null,
          loaded_model_key: null,
          has_token: true,
          last_error: null,
        },
      ]);

      expect(errors).toEqual([]);
      const vramPill = hostEl.querySelector('.stat-pill.vram');
      expect(vramPill.textContent).toBe('NVIDIA RTX 4090: 20.4 / 24.0 GB free');
      expect(vramPill.style.display).not.toBe('none');
    } finally {
      window.removeEventListener('error', onError);
    }
  });
});
