import { describe, it, expect, beforeEach } from 'vitest';
import './persist.js';
import './bases.js';
import './app.js';
import './gallery.js';

const APP_STATE_KEY = 'diffusers-ui:app-state';
const GALLERY_STATE_KEY = 'diffusers-ui:gallery-state';

beforeEach(() => {
  localStorage.clear();
  // Reset bases to the built-in fallback; suites that simulate a hydrated app
  // inject the API payload explicitly (like app.init() → loadBases()).
  window.setBaseSpecs(null);
});

// Simulated GET /api/v2/models/bases payload (spec_to_public_dict shape).
// Production hydrates bases.js with this; nothing else in the frontend knows
// these bases exist.
const API_BASE_SPECS = [
  {
    id: 'krea2', label: 'Krea 2', badge_label: 'Krea 2',
    install_hint: 'Krea 2 repos are gated by the Krea Community License.',
    name_patterns: ['krea'], default_steps: 28, default_cfg: 4.5,
    variant_defaults: [{ substring: 'turbo', steps: 8, cfg: 0.0 }],
    capabilities: { resolutionStep: 16, preview: null, schedulerSwap: false,
      stepCallback: true, compel: false, cfgRescale: false, img2img: false,
      loras: false, merges: false, quantization: true },
  },
  {
    id: 'openmoss', label: 'MOSS-Image (OpenMOSS)', badge_label: 'MOSS-Image',
    install_hint: 'MOSS-Image ships custom Python.',
    name_patterns: ['moss'], default_steps: 50, default_cfg: 3.0,
    variant_defaults: [],
    capabilities: { resolutionStep: 16, preview: null, schedulerSwap: false,
      stepCallback: false, compel: false, cfgRescale: false, img2img: false,
      loras: false, merges: false, quantization: true },
  },
  {
    id: 'sana', label: 'SANA', badge_label: 'sana',
    install_hint: null, name_patterns: ['sana'],
    default_steps: null, default_cfg: null, variant_defaults: [],
    capabilities: { resolutionStep: 32, preview: 'sana', schedulerSwap: true,
      stepCallback: true, compel: true, cfgRescale: false, img2img: true,
      loras: true, merges: true, quantization: true },
  },
  {
    id: 'sdxl', label: 'SDXL', badge_label: 'sdxl',
    install_hint: null, name_patterns: ['xl', 'sdxl'],
    default_steps: null, default_cfg: null, variant_defaults: [],
    capabilities: { resolutionStep: 8, preview: 'sdxl', schedulerSwap: true,
      stepCallback: true, compel: true, cfgRescale: true, img2img: true,
      loras: true, merges: false, quantization: false },
  },
  {
    id: 'sd-2', label: 'SD 2.x', badge_label: 'sd-2',
    install_hint: null, name_patterns: ['2.0', '2-', 'sd2'],
    default_steps: null, default_cfg: null, variant_defaults: [],
    capabilities: { resolutionStep: 8, preview: 'sd1', schedulerSwap: true,
      stepCallback: true, compel: true, cfgRescale: true, img2img: true,
      loras: true, merges: false, quantization: false },
  },
  {
    id: 'sd-1', label: 'SD 1.x', badge_label: 'sd-1',
    install_hint: null, name_patterns: [],
    default_steps: null, default_cfg: null, variant_defaults: [],
    capabilities: { resolutionStep: 8, preview: 'sd1', schedulerSwap: true,
      stepCallback: true, compel: true, cfgRescale: true, img2img: true,
      loras: true, merges: false, quantization: false },
  },
];

describe('app _restoreUiState', () => {
  it('applies scalars and restores composite state', () => {
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({
      prompt: 'a cat', negativePrompt: 'blur', seed: 42, width: 1024, height: 768,
      steps: 30, cfg: 8, cfgRescale: 0.3, sampler: 'euler', predictionType: 'epsilon',
      batchCount: 3, autoSelectLatest: false, showPreview: false, showInfoOverlay: true,
      lockAspectRatio: true, selectedAspectRatio: '4:3', sourceStrength: 0.5,
      activeTab: 'models', localScanPath: '/tmp/models', modelKey: 'm1', targetBoardId: 'b1',
      activeLoras: [{ filename: 'x.safetensors', strength: 1.0 }],
      sourceImage: { name: 'src.png', url: '/u', width: 512, height: 512 },
      cropRect: { left: 10, top: 20, width: 200, height: 300 },
      hfInstall: { repoId: 'o/r', name: 'My', base: 'sana', quantization: 'int8', apiKey: 'SECRET' },
    }));

    const c = window.app();
    c._restoreUiState();

    expect(c.prompt).toBe('a cat');
    expect(c.negativePrompt).toBe('blur');
    expect(c.seed).toBe(42);
    expect(c.width).toBe(1024);
    expect(c.height).toBe(768);
    expect(c.steps).toBe(30);
    expect(c.cfg).toBe(8);
    expect(c.cfgRescale).toBe(0.3);
    expect(c.sampler).toBe('euler');
    expect(c.predictionType).toBe('epsilon');
    expect(c.batchCount).toBe(3);
    expect(c.autoSelectLatest).toBe(false);
    expect(c.showPreview).toBe(false);
    expect(c.showInfoOverlay).toBe(true);
    expect(c.lockAspectRatio).toBe(true);
    expect(c.sourceStrength).toBe(0.5);
    expect(c.activeTab).toBe('models');
    expect(c.localScanPath).toBe('/tmp/models');
    expect(c.modelKey).toBe('m1');
    expect(c.targetBoardId).toBe('b1');

    expect(c.activeLoras).toEqual([{ filename: 'x.safetensors', strength: 1.0 }]);
    expect(c.sourceImage).toEqual({ name: 'src.png', url: '/u', width: 512, height: 512 });
    expect(c.cropRect).toEqual({ left: 10, top: 20, width: 200, height: 300 });

    expect(c.hfInstall.repoId).toBe('o/r');
    expect(c.hfInstall.name).toBe('My');
    expect(c.hfInstall.base).toBe('sana');
    expect(c.hfInstall.quantization).toBe('int8');
    expect(c.hfInstall.apiKey).toBe('');
    expect(c.hfInstall._nameAutoFilled).toBe(false);
  });

  it('clamps batchCount to at least 1', () => {
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({ batchCount: 0, width: 512, height: 512 }));
    const c = window.app();
    c._restoreUiState();
    expect(c.batchCount).toBe(1);
  });

  it('clamps cropRect to source bounds', () => {
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({
      sourceImage: { name: 's', url: '/u', width: 100, height: 80 },
      cropRect: { left: 500, top: 500, width: 300, height: 50 },
    }));
    const c = window.app();
    c._restoreUiState();
    expect(c.sourceImage).toEqual({ name: 's', url: '/u', width: 100, height: 80 });
    expect(c.cropRect.left).toBe(36);
    expect(c.cropRect.top).toBe(16);
    expect(c.cropRect.width).toBe(100);
    expect(c.cropRect.height).toBe(64);
  });

  it('no-ops on corrupt or foreign saved state', () => {
    localStorage.setItem(APP_STATE_KEY, 'not json');
    const c = window.app();
    expect(() => c._restoreUiState()).not.toThrow();
    expect(c.prompt).toBe('');
    expect(c.batchCount).toBe(1);
  });
});

describe('app _persistUiState', () => {
  it('round-trips through localStorage without persisting the HF API key', () => {
    const c = window.app();
    c.prompt = 'hello world';
    c.seed = 7;
    c.modelKey = 'm1';
    c.hfInstall.repoId = 'o/r';
    c.hfInstall.name = 'Repo';
    c.hfInstall.base = 'sdxl';
    c.hfInstall.quantization = 'int8';
    c.hfInstall.apiKey = 'SECRET';
    c._persistUiState(true);

    const raw = JSON.parse(localStorage.getItem(APP_STATE_KEY));
    expect(raw.prompt).toBe('hello world');
    expect(raw.seed).toBe(7);
    expect(raw.modelKey).toBe('m1');
    expect(raw.hfInstall).toEqual({ repoId: 'o/r', name: 'Repo', base: 'sdxl', quantization: 'int8', vaeTiling: false, useCompel: true });
    expect(raw.hfInstall.apiKey).toBeUndefined();

    const c2 = window.app();
    c2._restoreUiState();
    expect(c2.prompt).toBe('hello world');
    expect(c2.seed).toBe(7);
    expect(c2.modelKey).toBe('m1');
    expect(c2.hfInstall.apiKey).toBe('');
  });
});

describe('app _validateRestoredUiState', () => {
  beforeEach(() => {
    // Models carry bases like krea2/openmoss that only exist after the app has
    // been hydrated from /api/v2/models/bases — replicate that setup.
    window.setBaseSpecs(API_BASE_SPECS);
  });

  it('falls back to the first model when the restored modelKey is stale', () => {
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({ modelKey: 'ghost', width: 512, height: 512 }));
    const c = window.app();
    c.models = [{ key: 'm1', base: 'sd-1', name: 'M1' }, { key: 'm2', base: 'sd-1', name: 'M2' }];
    c._restoreUiState();
    c._validateRestoredUiState();
    expect(c.modelKey).toBe('m1');
  });

  it('keeps a valid restored modelKey', () => {
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({ modelKey: 'm2', width: 512, height: 512 }));
    const c = window.app();
    c.models = [{ key: 'm1', base: 'sd-1', name: 'M1' }, { key: 'm2', base: 'sd-1', name: 'M2' }];
    c._restoreUiState();
    c._validateRestoredUiState();
    expect(c.modelKey).toBe('m2');
  });

  it('drops restored LoRAs whose filename no longer exists', () => {
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({
      activeLoras: [
        { filename: 'keep.safetensors', strength: 1.0 },
        { filename: 'gone.safetensors', strength: 0.5 },
      ],
    }));
    const c = window.app();
    c.loraEntries = [{ filename: 'keep.safetensors', name: 'Keep' }];
    c._restoreUiState();
    c._validateRestoredUiState();
    expect(c.activeLoras).toEqual([{ filename: 'keep.safetensors', strength: 1.0 }]);
  });

  it('snaps resolution to the restored model step (sana → 32)', () => {
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({ modelKey: 'sana1', width: 500, height: 600 }));
    const c = window.app();
    c.models = [{ key: 'sana1', base: 'sana', name: 'S' }];
    c._restoreUiState();
    c._validateRestoredUiState();
    expect(c.resolutionStep).toBe(32);
    expect(c.width).toBe(512);
    expect(c.height).toBe(608);
  });

  it('snaps resolution to the restored model step (krea2 → 16)', () => {
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({ modelKey: 'k2', width: 500, height: 600 }));
    const c = window.app();
    c.models = [{ key: 'k2', base: 'krea2', name: 'Krea 2' }];
    c._restoreUiState();
    c._validateRestoredUiState();
    expect(c.resolutionStep).toBe(16);
    expect(c.width).toBe(496);   // round(500/16)*16
    expect(c.height).toBe(608);  // round(600/16)*16
  });

  it('snaps resolution to the restored model step (openmoss → 16)', () => {
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({ modelKey: 'm1', width: 500, height: 600 }));
    const c = window.app();
    c.models = [{ key: 'm1', base: 'openmoss', name: 'MOSS-Image' }];
    c._restoreUiState();
    c._validateRestoredUiState();
    expect(c.resolutionStep).toBe(16);
    expect(c.width % 16).toBe(0);
    expect(c.height % 16).toBe(0);
  });

  it('applies per-base defaults on model change (krea2 turbo)', () => {
    const c = window.app();
    c.models = [{ key: 'k1', base: 'krea2', name: 'Krea-2-Turbo' }];
    c.modelKey = 'k1'; c.sampler = 'dpmpp_2m'; c.steps = 20; c.cfg = 7.5;
    c._onModelKeyChange();
    expect(c.steps).toBe(8);
    expect(c.cfg).toBe(0.0);
    expect(c.sampler).toBe('euler_flowmatch_dynshift'); // dpmpp coerced away
  });

  it('applies per-base defaults on model change (openmoss 50/3.0)', () => {
    const c = window.app();
    c.models = [{ key: 'm1', base: 'openmoss', name: 'MOSS-Image-Base' }];
    c.modelKey = 'm1'; c.sampler = 'euler_a'; c.steps = 20; c.cfg = 7.5;
    c._onModelKeyChange();
    expect(c.steps).toBe(50);
    expect(c.cfg).toBe(3.0);
    expect(c.sampler).toBe('euler_flowmatch_dynshift');
  });

  it('sampler options shrink for schedulerSwap=false bases', () => {
    const c = window.app();
    c.models = [{ key: 'm1', base: 'sd-1', name: 'SD' }];
    c.modelKey = 'm1';
    expect(c.samplerOptions().length).toBeGreaterThan(5);
    c.models = [{ key: 'm2', base: 'openmoss', name: 'MOSS' }];
    c.modelKey = 'm2';
    expect(c.samplerOptions()).toEqual([
      'euler_flowmatch_dynshift', 'euler_flowmatch_shift1', 'euler_flowmatch_shift8',
    ]);
  });

  it('keeps flow-match samplers untouched when switching to openmoss', () => {
    const c = window.app();
    c.models = [{ key: 'm1', base: 'openmoss', name: 'MOSS' }];
    c.modelKey = 'm1'; c.sampler = 'euler_flowmatch_shift8';
    c._onModelKeyChange();
    expect(c.sampler).toBe('euler_flowmatch_shift8');
  });
});

describe('dynamic BaseSpec hydration (hrp.3)', () => {
  // A base the JS has NEVER heard of: identical payload shape to the real
  // /api/v2/models/bases rows. If any frontend change reintroduces hardcoded
  // per-base logic, these tests fail without touching this fixture.
  const ACME_SPECS = [
    {
      id: 'acme', label: 'Acme Diffusion', badge_label: 'ACME',
      install_hint: 'Acme models need the Acme license accepted first.',
      name_patterns: ['acme'], default_steps: 30, default_cfg: 5.0,
      variant_defaults: [{ substring: 'turbo', steps: 6, cfg: 0.0 }],
      capabilities: { resolutionStep: 16, preview: null, schedulerSwap: false,
        stepCallback: true, compel: false, cfgRescale: false, img2img: false,
        loras: false, merges: false, quantization: true },
    },
    ...API_BASE_SPECS,
  ];

  it('capabilities + labels come from the injected spec', () => {
    window.setBaseSpecs(ACME_SPECS);
    expect(window.baseCapabilities('acme').resolutionStep).toBe(16);
    expect(window.baseCapabilities('acme').quantization).toBe(true);
    const c = window.app();
    expect(c.baseLabel('acme')).toBe('ACME');
    c.hfInstall.base = 'acme';
    expect(c.installBaseHint()).toBe('Acme models need the Acme license accepted first.');
    c.hfInstall.base = 'sd-1';
    expect(c.installBaseHint()).toBe('');
  });

  it('guessBaseFromId matches the injected name_patterns', () => {
    window.setBaseSpecs(ACME_SPECS);
    const c = window.app();
    expect(c._guessBaseFromId('Some-Acme-Model-v1')).toBe('acme');
    // acme is checked first, ahead of the generic fallbacks
    expect(window.guessBaseFromId('acme-2-xl')).toBe('acme');
  });

  it('_onModelKeyChange applies injected sampling defaults + resolution step', () => {
    window.setBaseSpecs(ACME_SPECS);
    const c = window.app();
    c.availableBases = window.getBaseSpecs();
    expect(c.availableBases.map(b => b.id)[0]).toBe('acme');

    // variant default wins when the model name contains its substring
    c.models = [{ key: 'a1', base: 'acme', name: 'Acme-Turbo-Lite' }];
    c.modelKey = 'a1'; c.steps = 20; c.cfg = 7.5; c.sampler = 'dpmpp_2m';
    c._onModelKeyChange();
    expect(c.steps).toBe(6);
    expect(c.cfg).toBe(0.0);
    expect(c.resolutionStep).toBe(16);
    expect(c.sampler).toBe('euler_flowmatch_dynshift');

    // otherwise the base's plain defaults
    c.models = [{ key: 'a2', base: 'acme', name: 'Acme Base' }];
    c.modelKey = 'a2'; c.steps = 20; c.cfg = 7.5;
    c._onModelKeyChange();
    expect(c.steps).toBe(30);
    expect(c.cfg).toBe(5.0);

    // an unknown base keeps the user's values
    c.models = [{ key: 'z', base: 'not-hydrated', name: 'X' }];
    c.modelKey = 'z'; c.steps = 21; c.cfg = 6.5;
    c._onModelKeyChange();
    expect(c.steps).toBe(21);
    expect(c.cfg).toBe(6.5);
  });
});

describe('app _validateTargetBoard', () => {
  it('clears a stale targetBoardId', () => {
    const c = window.app();
    c.targetBoardId = 'ghost';
    c._galleries = [{ board_id: 'b1', board_name: 'B1' }];
    c._validateTargetBoard();
    expect(c.targetBoardId).toBeNull();
  });

  it('keeps a valid targetBoardId', () => {
    const c = window.app();
    c.targetBoardId = 'b1';
    c._galleries = [{ board_id: 'b1', board_name: 'B1' }];
    c._validateTargetBoard();
    expect(c.targetBoardId).toBe('b1');
  });
});

describe('gallery state', () => {
  it('round-trips _persistGalleryUiState / _restoreGalleryUiState', () => {
    const g = window.gallery();
    g.selectedBoardId = 'b2';
    g.search = 'cat';
    g.sortBy = 'created_at';
    g.sortDir = 'asc';
    g.starredFirst = true;
    g.thumbsPerRow = 5;
    g._persistGalleryUiState(true);

    const g2 = window.gallery();
    g2._restoreGalleryUiState();
    expect(g2.selectedBoardId).toBe('b2');
    expect(g2.search).toBe('cat');
    expect(g2.sortBy).toBe('created_at');
    expect(g2.sortDir).toBe('asc');
    expect(g2.starredFirst).toBe(true);
    expect(g2.thumbsPerRow).toBe(5);
  });

  it('ignores an out-of-range thumbsPerRow and non-string fields', () => {
    localStorage.setItem(GALLERY_STATE_KEY, JSON.stringify({
      selectedBoardId: 42, search: 'ok', sortBy: 'created_at', sortDir: 'asc',
      starredFirst: 1, thumbsPerRow: 99,
    }));
    const g = window.gallery();
    g._restoreGalleryUiState();
    expect(g.selectedBoardId).toBeNull();
    expect(g.search).toBe('ok');
    expect(g.sortBy).toBe('created_at');
    expect(g.sortDir).toBe('asc');
    expect(g.starredFirst).toBe(false);
    expect(g.thumbsPerRow).toBe(3);
  });

  it('round-trips the remembered move destination', () => {
    const g = window.gallery();
    g._moveTargetBoardId = 'b9';
    g._persistGalleryUiState(true);

    const g2 = window.gallery();
    g2._restoreGalleryUiState();
    expect(g2._moveTargetBoardId).toBe('b9');
  });

  it('openMoveModal pre-selects a remembered destination that still exists', () => {
    const g = window.gallery();
    g.galleries = [{ board_id: 'b1' }, { board_id: 'b2' }];
    g.selectedBoardId = 'b1';
    g._moveTargetBoardId = 'b2';
    g.openMoveModal();
    expect(g.moveModal.open).toBe(true);
    expect(g.moveModal.targetBoardId).toBe('b2');
  });

  it('openMoveModal ignores a stale or current-board destination', () => {
    const g = window.gallery();
    g.galleries = [{ board_id: 'b1' }, { board_id: 'b2' }];
    g.selectedBoardId = 'b1';

    g._moveTargetBoardId = 'gone';   // no longer exists
    g.openMoveModal();
    expect(g.moveModal.targetBoardId).toBeNull();

    g._moveTargetBoardId = 'b1';     // the board we're currently viewing
    g.openMoveModal();
    expect(g.moveModal.targetBoardId).toBeNull();
  });
});
