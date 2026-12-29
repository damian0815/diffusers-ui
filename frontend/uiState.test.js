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
//
// allowed_samplers mirrors what backend/model_registry/bases.py declares per
// base (preference-ordered; index 0 is the default). krea2/openmoss omit it on
// purpose: they still exercise the schedulerSwap fallback in bases.js.
const FLOW_SAMPLERS = ['euler_flowmatch_dynshift', 'euler_flowmatch_shift1', 'euler_flowmatch_shift8'];
const SD_SAMPLERS = ['dpmpp_2m', 'dpmpp', 'dpmpp_sde', 'dpmpp_sde_k', 'dpmpp_2m_sde',
  'dpmpp_2m_sde_k', 'dpmpp_3m', 'euler', 'euler_a', 'ddim', 'lms', 'kdpm_2_a'];

const API_BASE_SPECS = [
  {
    id: 'krea2', label: 'Krea 2', badge_label: 'Krea 2',
    install_hint: 'Krea 2 repos are gated by the Krea Community License.',
    name_patterns: ['krea'], default_steps: 28, default_cfg: 4.5,
    variant_defaults: [{ substring: 'turbo', steps: 8, cfg: 0.0, cfg_locked: true }],
    capabilities: { resolutionStep: 16, preview: null, schedulerSwap: false,
      stepCallback: true, compel: false, cfgRescale: false, img2img: false,
      loras: false, merges: false, quantization: true, trainedNull: false },
  },
  {
    id: 'openmoss', label: 'MOSS-Image (OpenMOSS)', badge_label: 'MOSS-Image',
    install_hint: 'MOSS-Image ships custom Python.',
    name_patterns: ['moss'], default_steps: 50, default_cfg: 3.0,
    variant_defaults: [],
    capabilities: { resolutionStep: 16, preview: null, schedulerSwap: false,
      stepCallback: false, compel: false, cfgRescale: false, img2img: false,
      loras: false, merges: false, quantization: true, trainedNull: false },
  },
  {
    id: 'sana', label: 'SANA', badge_label: 'sana',
    install_hint: null, name_patterns: ['sana'],
    default_steps: null, default_cfg: null, variant_defaults: [],
    // SANA swaps schedulers but is flow-prediction: an epsilon sampler (the old
    // queue-wide euler_a default) dies mid-denoise (diffusers-ui-43e).
    allowed_samplers: FLOW_SAMPLERS,
    capabilities: { resolutionStep: 32, preview: 'sana', schedulerSwap: true,
      stepCallback: true, compel: true, cfgRescale: false, img2img: true,
      loras: true, merges: true, quantization: true, trainedNull: true },
  },
  {
    id: 'sdxl', label: 'SDXL', badge_label: 'sdxl',
    install_hint: null, name_patterns: ['xl', 'sdxl'],
    default_steps: null, default_cfg: null, variant_defaults: [],
    allowed_samplers: SD_SAMPLERS,
    capabilities: { resolutionStep: 8, preview: 'sdxl', schedulerSwap: true,
      stepCallback: true, compel: true, cfgRescale: true, img2img: true,
      loras: true, merges: false, quantization: false, trainedNull: false },
  },
  {
    id: 'sd-2', label: 'SD 2.x', badge_label: 'sd-2',
    install_hint: null, name_patterns: ['2.0', '2-', 'sd2'],
    default_steps: null, default_cfg: null, variant_defaults: [],
    allowed_samplers: SD_SAMPLERS,
    capabilities: { resolutionStep: 8, preview: 'sd1', schedulerSwap: true,
      stepCallback: true, compel: true, cfgRescale: true, img2img: true,
      loras: true, merges: false, quantization: false, trainedNull: false },
  },
  {
    id: 'sd-1', label: 'SD 1.x', badge_label: 'sd-1',
    install_hint: null, name_patterns: [],
    default_steps: null, default_cfg: null, variant_defaults: [],
    allowed_samplers: SD_SAMPLERS,
    capabilities: { resolutionStep: 8, preview: 'sd1', schedulerSwap: true,
      stepCallback: true, compel: true, cfgRescale: true, img2img: true,
      loras: true, merges: false, quantization: false, trainedNull: false },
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
    expect(raw.hfInstall).toEqual({ repoId: 'o/r', name: 'Repo', base: 'sdxl', quantization: 'int8', vaeTiling: false, useCompel: true, cfgLocked: false });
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
    c.loraEntries = [{ key: 'uuid-keep', filename: 'keep.safetensors', name: 'Keep' }];
    c._restoreUiState();
    c._validateRestoredUiState();
    // Legacy filename rows are migrated onto the registered key; unmatched ones drop.
    expect(c.activeLoras).toEqual([{ key: 'uuid-keep', strength: 1.0 }]);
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
    c.sampler = 'dpmpp_2m'; c.steps = 20; c.cfg = 7.5;
    c.selectModel('k1');
    expect(c.modelKey).toBe('k1');
    expect(c.steps).toBe(8);
    expect(c.cfg).toBe(0.0);
    expect(c.sampler).toBe('euler_flowmatch_dynshift'); // dpmpp coerced away
  });

  it('applies per-base defaults on model change (openmoss 50/3.0)', () => {
    const c = window.app();
    c.models = [{ key: 'm1', base: 'openmoss', name: 'MOSS-Image-Base' }];
    c.sampler = 'euler_a'; c.steps = 20; c.cfg = 7.5;
    c.selectModel('m1');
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
    c.sampler = 'euler_flowmatch_shift8';
    c.selectModel('m1');
    expect(c.sampler).toBe('euler_flowmatch_shift8');
  });

  // SANA swaps schedulers (schedulerSwap=true) but is a flow-prediction base, so
  // the capability alone does not decide the list — the base's allowed_samplers
  // does (diffusers-ui-43e: the inherited euler_a died mid-denoise).
  it('sana is restricted to the flow family despite schedulerSwap=true', () => {
    window.setBaseSpecs(API_BASE_SPECS);
    const c = window.app();
    c.models = [{ key: 's1', base: 'sana', name: 'SANA 1.5' }];
    c.modelKey = 's1';
    expect(c.genCaps().schedulerSwap).toBe(true);
    expect(c.samplerOptions()).toEqual(FLOW_SAMPLERS);
  });

  it('model switch coerces an epsilon sampler away from sana, and back', () => {
    window.setBaseSpecs(API_BASE_SPECS);
    const c = window.app();
    c.models = [{ key: 'x', base: 'sd-1', name: 'SD' },
                { key: 's1', base: 'sana', name: 'SANA' }];
    c.sampler = 'euler_a';
    c.selectModel('x');
    expect(c.sampler).toBe('euler_a');          // legal on the SD base
    c.selectModel('s1');
    expect(c.sampler).toBe('euler_flowmatch_dynshift');
    c.selectModel('x');
    expect(c.sampler).toBe('dpmpp_2m');         // sana's flow sampler is illegal here
  });

  it('restoring persisted state coerces a sampler the restored model cannot run', () => {
    window.setBaseSpecs(API_BASE_SPECS);
    localStorage.setItem(APP_STATE_KEY, JSON.stringify({ modelKey: 's1', sampler: 'euler_a' }));
    const c = window.app();
    c.models = [{ key: 's1', base: 'sana', name: 'SANA' }];
    c._restoreUiState();
    c._validateRestoredUiState();
    expect(c.sampler).toBe('euler_flowmatch_dynshift');
  });

  it("adopting an image's sampler respects the current base's policy", () => {
    window.setBaseSpecs(API_BASE_SPECS);
    const c = window.app();
    c.models = [{ key: 's1', base: 'sana', name: 'SANA' }];
    c.modelKey = 's1'; c.sampler = 'euler_flowmatch_shift1';
    c.selectedImageMeta = { sampler: 'dpmpp_2m' };
    c.adoptField('sampler');
    expect(c.sampler).toBe('euler_flowmatch_dynshift');
  });
});

describe('sampler policy comes from the BaseSpec (bases.js)', () => {
  it('the built-in sana fallback row is already flow-only', () => {
    window.setBaseSpecs(null);
    expect(window.samplersForBase('sana')).toEqual(window.FALLBACK_FLOW_MATCH_SAMPLERS);
    expect(window.defaultSamplerForBase('sana')).toBe('euler_flowmatch_dynshift');
  });

  it('null means no restriction — unknown and SD-family bases keep every sampler', () => {
    window.setBaseSpecs(null);
    expect(window.samplersForBase('no-such-base')).toBeNull();
    expect(window.samplersForBase('sd-1')).toBeNull();
  });

  it('a declared allowed_samplers list wins over the schedulerSwap fallback', () => {
    window.setBaseSpecs([{
      id: 'weird', label: 'Weird', badge_label: 'WEIRD', name_patterns: [],
      allowed_samplers: ['ddim'],
      capabilities: { ...window.DEFAULT_SD_CAPS, schedulerSwap: false },
    }]);
    expect(window.samplersForBase('weird')).toEqual(['ddim']);
    expect(window.defaultSamplerForBase('weird')).toBe('ddim');
  });
});

describe('CFG lock comes from the BaseSpec (diffusers-ui-zqz)', () => {
  const LOCKED_SPECS = [{
    id: 'zimg', label: 'Z-Image', badge_label: 'ZI', name_patterns: ['z-image'],
    default_steps: 28, default_cfg: 4.0,
    variant_defaults: [{ substring: 'turbo', steps: 9, cfg: 0.0, cfg_locked: true }],
    capabilities: { ...window.DEFAULT_SD_CAPS, schedulerSwap: false },
  }];

  it('a cfg_locked variant row returns its value for matching names only', () => {
    window.setBaseSpecs(LOCKED_SPECS);
    expect(window.cfgLockForModel({ base: 'zimg', name: 'Z-Image-Turbo' })).toBe(0);
    // case-insensitive substring, like samplingDefaultsForModel
    expect(window.cfgLockForModel({ base: 'zimg', name: 'z-image-turbo-8bit' })).toBe(0);
    expect(window.cfgLockForModel({ base: 'zimg', name: 'Z-Image-Base' })).toBeNull();
  });

  it('rows without the flag impose no lock (pre-change API payloads)', () => {
    window.setBaseSpecs([{
      id: 'zimg', label: 'Z-Image', badge_label: 'ZI', name_patterns: [],
      variant_defaults: [{ substring: 'turbo', steps: 9, cfg: 0.0 }], // old shape
      capabilities: { ...window.DEFAULT_SD_CAPS, schedulerSwap: false },
    }]);
    expect(window.cfgLockForModel({ base: 'zimg', name: 'Z-Image-Turbo' })).toBeNull();
    expect(window.cfgLockForModel({ base: 'nope', name: 'anything' })).toBeNull();
    expect(window.cfgLockForModel(undefined)).toBeNull();
  });

  it('_coerceCfgToModel snaps CFG to the lock; unlocked models keep user values', () => {
    window.setBaseSpecs(LOCKED_SPECS);
    const c = window.app();
    c.models = [{ key: 't1', base: 'zimg', name: 'Z-Image-Turbo' }];
    c.modelKey = 't1'; c.cfg = 4.0;
    expect(c.cfgLock()).toBe(0);
    c._coerceCfgToModel();
    expect(c.cfg).toBe(0);
    c.models = [{ key: 't2', base: 'zimg', name: 'Z-Image-Base' }];
    c.modelKey = 't2'; c.cfg = 4.0;
    c._coerceCfgToModel();
    expect(c.cfg).toBe(4.0);
    expect(c.cfgLock()).toBeNull();
  });

  it('adoptSettings("steps" / "all") and _buildEnqueueBody honor cfgLock', () => {
    window.setBaseSpecs(LOCKED_SPECS);
    const c = window.app();
    c.models = [{ key: 't1', base: 'zimg', name: 'Z-Image-Turbo' }];
    c.modelKey = 't1';
    c.selectedImageMeta = {
      prompt: 'hi', negative_prompt: '', model_key: 't1',
      width: 512, height: 512, steps: 28, cfg: 7.5,
      cfg_rescale_multiplier: 0, sampler: 'euler_flowmatch_dynshift',
      prediction_type: 'default', seed: 42,
    };

    c.adoptSettings('steps');
    expect(c.cfg).toBe(0);

    c.cfg = 4.5; // simulate drifted state
    expect(c._buildEnqueueBody(false).batch.cfg).toBe(0);

    c.adoptSettings('all');
    expect(c.cfg).toBe(0);
  });

  it('explicit model.cfg_locked overrides name heuristic and HF install defaults from turbo', () => {
    window.setBaseSpecs(LOCKED_SPECS);
    // Explicit boolean beats name matching in both directions
    expect(window.cfgLockForModel({ base: 'sd-1', name: 'Custom Distilled', cfg_locked: true })).toBe(0);
    expect(window.cfgLockForModel({ base: 'zimg', name: 'Z-Image-Turbo', cfg_locked: false })).toBeNull();
    // Helper defaults true iff 'turbo' appears in name or source
    expect(window.defaultCfgLockedForName('Z-Image-Turbo')).toBe(true);
    expect(window.defaultCfgLockedForName('Custom', 'org/model-turbo-v1')).toBe(true);
    expect(window.defaultCfgLockedForName('Z-Image-Base', 'org/z-image')).toBe(false);

    // HF install auto-checks cfgLocked when 'turbo' is in repoId, unless manually toggled
    const c = window.app();
    c.hfInstall.repoId = 'Tongyi-MAI/Z-Image-Turbo';
    c.onHfRepoIdInput();
    expect(c.hfInstall.cfgLocked).toBe(true);

    c.hfInstall.repoId = 'Tongyi-MAI/Z-Image-Base';
    c.onHfRepoIdInput();
    expect(c.hfInstall.cfgLocked).toBe(false);

    // Manual override is respected on subsequent edits
    c.hfInstall.cfgLocked = true;
    c.hfInstall._cfgLockedManual = true;
    c.hfInstall.repoId = 'org/plain-model';
    c.onHfRepoIdInput();
    expect(c.hfInstall.cfgLocked).toBe(true);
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
        loras: false, merges: false, quantization: true, trainedNull: false },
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

  it('selectModel applies injected sampling defaults + resolution step', () => {
    window.setBaseSpecs(ACME_SPECS);
    const c = window.app();
    c.availableBases = window.getBaseSpecs();
    expect(c.availableBases.map(b => b.id)[0]).toBe('acme');

    // variant default wins when the model name contains its substring
    c.models = [{ key: 'a1', base: 'acme', name: 'Acme-Turbo-Lite' }];
    c.steps = 20; c.cfg = 7.5; c.sampler = 'dpmpp_2m';
    c.selectModel('a1');
    expect(c.steps).toBe(6);
    expect(c.cfg).toBe(0.0);
    expect(c.resolutionStep).toBe(16);
    expect(c.sampler).toBe('euler_flowmatch_dynshift');

    // otherwise the base's plain defaults
    c.models = [{ key: 'a2', base: 'acme', name: 'Acme Base' }];
    c.steps = 20; c.cfg = 7.5;
    c.selectModel('a2');
    expect(c.steps).toBe(30);
    expect(c.cfg).toBe(5.0);

    // an unknown base keeps the user's values
    c.models = [{ key: 'z', base: 'not-hydrated', name: 'X' }];
    c.steps = 21; c.cfg = 6.5;
    c.selectModel('z');
    expect(c.steps).toBe(21);
    expect(c.cfg).toBe(6.5);
  });

  it('selectModel({ applyDefaults: false }) conforms invariants without clobbering steps/cfg', () => {
    window.setBaseSpecs(ACME_SPECS);
    const c = window.app();
    c.models = [
      { key: 's1', base: 'sana', name: 'SANA 1.5' },
      { key: 'a1', base: 'acme', name: 'Acme-Turbo-Lite' },
    ];
    c.selectModel('s1');
    expect(c.resolutionStep).toBe(32);

    c.steps = 12; c.cfg = 3.5; c.sampler = 'dpmpp_2m';
    c.selectModel('a1', { applyDefaults: false });
    expect(c.modelKey).toBe('a1');
    expect(c.resolutionStep).toBe(16);
    expect(c.sampler).toBe('euler_flowmatch_dynshift');
    expect(c.steps).toBe(12);
    expect(c.cfg).toBe(3.5);
  });

  it('adoptSettings("all") switches model before snapping size and preserves adopted steps', () => {
    window.setBaseSpecs([
      {
        id: 'zimage', label: 'Z-Image', badge_label: 'ZI', name_patterns: ['z-image'],
        default_steps: 28, default_cfg: 4.0,
        variant_defaults: [{ substring: 'turbo', steps: 9, cfg: 0.0, cfg_locked: true }],
        allowed_samplers: FLOW_SAMPLERS,
        capabilities: { ...window.DEFAULT_SD_CAPS, resolutionStep: 16, schedulerSwap: false },
      },
      ...API_BASE_SPECS,
    ]);
    const c = window.app();
    c.models = [
      { key: 'sana1', base: 'sana', name: 'SANA 1.5' },
      { key: 'zi1', base: 'zimage', name: 'Z-Image-Turbo' },
    ];
    // Start on SANA (resolutionStep = 32)
    c.selectModel('sana1');
    expect(c.resolutionStep).toBe(32);

    // Adopt a Z-Image-Turbo render with width=912 (divisible by 16, NOT 32) and steps=8 (≠ default 9)
    c.selectedImageMeta = {
      prompt: 'a cat', negative_prompt: '', model_key: 'zi1',
      width: 912, height: 1024, steps: 8, cfg: 0,
      cfg_rescale_multiplier: 0, sampler: 'euler_flowmatch_dynshift',
      prediction_type: 'default', seed: 123,
    };
    c.adoptSettings('all');
    expect(c.modelKey).toBe('zi1');
    expect(c.resolutionStep).toBe(16);
    expect(c.width).toBe(912);   // not snapped to 928 by stale step-32
    expect(c.height).toBe(1024);
    expect(c.steps).toBe(8);     // not overwritten with variant default 9
    expect(c.cfg).toBe(0);
  });

  it('adoptSettings("model") and adoptField("model") apply the adopted model defaults', () => {
    window.setBaseSpecs(ACME_SPECS);
    const c = window.app();
    c.models = [
      { key: 's1', base: 'sana', name: 'SANA 1.5' },
      { key: 'a1', base: 'acme', name: 'Acme-Turbo-Lite' },
    ];
    c.selectModel('s1');
    c.steps = 25; c.cfg = 4.5;
    c.selectedImageMeta = { model_key: 'a1' };

    c.adoptSettings('model');
    expect(c.modelKey).toBe('a1');
    expect(c.resolutionStep).toBe(16);
    expect(c.steps).toBe(6);
    expect(c.cfg).toBe(0.0);

    // Same via adoptField('model')
    c.selectModel('s1');
    c.steps = 25; c.cfg = 4.5;
    c.adoptField('model');
    expect(c.modelKey).toBe('a1');
    expect(c.resolutionStep).toBe(16);
    expect(c.steps).toBe(6);
    expect(c.cfg).toBe(0.0);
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

describe('per-generation CFG null switch (diffusers-ui-gs7)', () => {
  beforeEach(() => window.setBaseSpecs(API_BASE_SPECS));

  it('shows for sana only, driven by the capability row', () => {
    const c = window.app();
    c.models = [{ key: 's1', base: 'sana', name: 'SANA 1.5' }];
    c.modelKey = 's1';
    expect(c.genCaps().trainedNull).toBe(true);

    for (const base of ['sd-1', 'sdxl', 'krea2', 'openmoss', 'zimage']) {
      c.models = [{ key: 'x', base, name: 'M' }];
      c.modelKey = 'x';
      expect(c.genCaps().trainedNull).toBe(false);   // undefined ⇒ hidden
    }
  });

  it('imageCaps gates the info-overlay row on the image\'s own model base', () => {
    const c = window.app();
    c.models = [{ key: 's1', base: 'sana', name: 'SANA 1.5' },
                { key: 'x1', base: 'sdxl', name: 'SDXL' }];
    c.modelKey = 'x1';                                   // SDXL selected now…
    expect(c.genCaps().trainedNull).toBe(false);
    expect(c.imageCaps({ model_key: 's1' }).trainedNull).toBe(true);  // …but a SANA image still shows the row
    expect(c.imageCaps(null).trainedNull).toBe(false);   // no image → safe
  });

  it('defaults to the trained null and is sent with every enqueue', () => {
    const c = window.app();
    expect(c.nullConditioning).toBe('trained');
    expect(c._buildEnqueueBody(false).batch.null_conditioning).toBe('trained');

    c.nullConditioning = 'empty';
    expect(c._buildEnqueueBody(false).batch.null_conditioning).toBe('empty');
  });

  it('persists and restores with the other control scalars', () => {
    const c = window.app();
    c.nullConditioning = 'empty';
    c._persistUiState(true);
    const raw = JSON.parse(localStorage.getItem(APP_STATE_KEY));
    expect(raw.nullConditioning).toBe('empty');

    const c2 = window.app();
    c2._restoreUiState();
    expect(c2.nullConditioning).toBe('empty');
  });

  it('adopting the negative prompt also adopts the recorded CFG-null choice', () => {
    const c = window.app();
    c.selectedImageMeta = { negative_prompt: 'blur', null_conditioning: 'empty' };
    c.adoptSettings('negative');
    expect(c.negativePrompt).toBe('blur');
    expect(c.nullConditioning).toBe('empty');

    // images recorded before the switch existed fall back to "trained"
    c.selectedImageMeta = { negative_prompt: 'blur' };
    c.nullConditioning = 'empty';
    c.adoptSettings('negative');
    expect(c.nullConditioning).toBe('trained');
  });
});

describe('null-embed provisioning (diffusers-ui-0p6)', () => {
  const item = (over = {}) => ({
    model_key: 'm1', name: 'Sana',
    probe: { source: 'Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers',
             stem: 'SANA1.5_1.6B_1024px', exists: false, repos: ['a', 'b'],
             cached_pth: null, ...(over.probe || {}) },
    job: over.job || null,
  });

  it('looks up the row state by model key', () => {
    const c = window.app();
    c.nullEmbeds = { items: [item()], sidecars: [] };
    expect(c.nullEmbedFor('m1')).not.toBeNull();
    expect(c.nullEmbedFor('nope')).toBeNull();
  });

  it('the hint says what the fetch will cost', () => {
    const c = window.app();
    expect(c.nullEmbedHint(item())).toMatch(/range-reading/);
    expect(c.nullEmbedHint(item({ probe: { cached_pth: '/cache/SANA.pth' } })))
      .toMatch(/cached SANA\.pth — no download/);
    expect(c.nullEmbedHint(item({ probe: { repos: [] } }))).toMatch(/local \.pth/);
    expect(c.nullEmbedHint(null)).toBe('');
  });

  it('ready line summarises provenance for the settled state', () => {
    const c = window.app();
    expect(c.nullEmbedReadyLine(item({
      probe: { exists: true, size_bytes: 2765160,
               provenance: { method: 'range', shape: [300, 2304] } },
    }))).toBe('range · 300×2304 · 2.6 MB');
    expect(c.nullEmbedReadyLine(item({ probe: { provenance: null } }))).toBe('installed');
  });

  it('copy candidates exclude the model\'s own sidecar', () => {
    const c = window.app();
    c.nullEmbeds = { items: [item()],
                     sidecars: [{ stem: 'SANA1.5_1.6B_1024px' }, { stem: 'Other' }] };
    expect(c.nullEmbedCopies('m1').map(s => s.stem)).toEqual(['Other']);
  });

  it('fetch posts the model key and shows progress immediately', async () => {
    const calls = [];
    window.fetch = async (url, opts) => {
      calls.push({ url, opts });
      return { ok: true, status: 200, json: async () => ({ started: true, job: { state: 'running', step: 'extracting' } }) };
    };
    const c = window.app();
    c.nullEmbeds = { items: [item()], sidecars: [] };
    await c.fetchNullEmbed(c.nullEmbedFor('m1'), { copyFrom: 'Other' });

    expect(calls[0].url).toBe('/api/v2/models/sana-null-embed');
    expect(JSON.parse(calls[0].opts.body)).toEqual({ model_key: 'm1', copy_from: 'Other' });
    expect(c.nullEmbedFor('m1').job.state).toBe('running');
    expect(c.nullEmbedRunning()).toBe(true);
    c._stopNullEmbedPolling();
    expect(c._nullEmbedTimer).toBeNull();
  });

  it('a rejected fetch surfaces the server detail, not a stack', async () => {
    window.fetch = async () => ({
      ok: false, status: 409,
      json: async () => ({ detail: 'A null-embed job for this model is already running' }),
    });
    const c = window.app();
    c.nullEmbeds = { items: [item()], sidecars: [] };
    await c.fetchNullEmbed(c.nullEmbedFor('m1'));
    expect(c.errorMessage).toMatch('already running');
  });
});

describe('null-embed reload hint (diffusers-ui-0p6)', () => {
  it('tells the user a loaded model keeps its old null until reload', () => {
    const c = window.app();
    const mk = (over = {}) => ({ model_key: 'm1', loaded: false, probe: { exists: true },
                                 job: null, ...over });
    expect(c.nullEmbedNeedsReload(mk({ loaded: true,
      job: { state: 'done', result: { method: 'range' } } }))).toBe(true);
    expect(c.nullEmbedNeedsReload(mk({ loaded: true,
      job: { state: 'done', result: { method: 'already-present' } } }))).toBe(false);
    expect(c.nullEmbedNeedsReload(mk({ loaded: false,
      job: { state: 'done', result: { method: 'cache' } } }))).toBe(false);
    expect(c.nullEmbedNeedsReload(null)).toBe(false);
  });
});
