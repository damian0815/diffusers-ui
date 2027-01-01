// Frontend projection of backend/model_registry/bases.py (BaseSpec).
//
// In production the active spec list is HYDRATED from
// GET /api/v2/models/bases during app.init() → loadBases() → setBaseSpecs(),
// so adding a base in Python requires zero edits here. The fallback below is
// deliberately minimal (the original SD1/SD2/SDXL/SANA rows) so the UI is
// usable before hydration and vitest tests can inject any spec list directly.
//
// Unknown bases fall back to the SD-family capability row, which matches what
// the old `base === 'sana' ? 32 : 8` ternary effectively did for every
// non-SANA base.

const DEFAULT_SD_CAPS = {
  resolutionStep: 8, preview: 'sd1', schedulerSwap: true, stepCallback: true,
  compel: true, cfgRescale: true, img2img: true, loras: true, merges: false,
  quantization: false, trainedNull: false, nag: false, img2imgImpl: 'native',
  // false only on bases whose __call__ has no negative_prompt kwarg
  // (flux2_klein, diffusers-ui-2xi.3) — the box would be an inert control.
  negativePrompt: true,
  mediaType: 'image', frameStep: 4, frameOffset: 1,
  defaultFrames: null, defaultFps: null,
};

// Same shape as one spec_to_public_dict() row from /api/v2/models/bases,
// ordered specificity-first like the backend registry.
const FALLBACK_BASE_SPECS = [
  { id: 'sana', label: 'SANA', badge_label: 'sana', name_patterns: ['sana'],
    // SANA is a flow-prediction base (diffusers-ui-43e): an epsilon sampler
    // builds a scheduler that dies mid-denoise. The backend declares this list;
    // it is repeated here only for the pre-hydration window.
    allowed_samplers: ['euler_flowmatch_dynshift', 'euler_flowmatch_shift1',
                       'euler_flowmatch_shift8'],
    capabilities: { resolutionStep: 32, preview: 'sana', schedulerSwap: true,
                    stepCallback: true, compel: true, cfgRescale: false,
                    img2img: true, loras: true, merges: true, quantization: true,
                    // SANA's training CFG-drop used the transformer's y_embedding
                    // buffer, so the Generate panel offers the null switch
                    // (diffusers-ui-gs7).
                    trainedNull: true, img2imgImpl: 'precomputed_timesteps',
                    negativePrompt: true, mediaType: 'image', frameStep: 4,
                    frameOffset: 1, defaultFrames: null, defaultFps: null } },
  { id: 'sdxl', label: 'SDXL', badge_label: 'sdxl', name_patterns: ['xl', 'sdxl'],
    capabilities: { ...DEFAULT_SD_CAPS, preview: 'sdxl' } },
  { id: 'sd-2', label: 'SD 2.x', badge_label: 'sd-2',
    name_patterns: ['2.0', '2-', 'sd2'], capabilities: { ...DEFAULT_SD_CAPS } },
  { id: 'sd-1', label: 'SD 1.x', badge_label: 'sd-1',
    name_patterns: [], capabilities: { ...DEFAULT_SD_CAPS } },
];

let BASE_SPECS_LIST = [];
let BASE_SPECS_BY_ID = {};

// Replace the active specs with an API response list. Passing null/undefined
// (or a non-array) restores the built-in fallback — used to reset between
// vitest cases.
function setBaseSpecs(list) {
  const specs = Array.isArray(list) && list.length ? list : FALLBACK_BASE_SPECS;
  BASE_SPECS_LIST = specs.filter(s => s && typeof s.id === 'string');
  BASE_SPECS_BY_ID = {};
  for (const spec of BASE_SPECS_LIST) BASE_SPECS_BY_ID[spec.id] = spec;
}

// Ordered array of specs (backend specificity order — also the dropdown order).
function getBaseSpecs() {
  return BASE_SPECS_LIST;
}

function baseSpec(base) {
  return BASE_SPECS_BY_ID[base] || null;
}

function baseCapabilities(base) {
  return baseSpec(base)?.capabilities || DEFAULT_SD_CAPS;
}

// Mirror the backend scanner heuristic: first spec (specificity order) whose
// name_patterns match the lowercased id wins; sd-1 is the fallback.
function guessBaseFromId(id) {
  const l = (id || '').toLowerCase();
  for (const spec of BASE_SPECS_LIST) {
    if ((spec.name_patterns || []).some(p => l.includes(p))) return spec.id;
  }
  return 'sd-1';
}

// Sampling defaults to apply on model switch: variant_defaults matched against
// the model name first, else the base's default_steps/default_cfg. null =>
// keep the user's current values. A null member (steps or cfg) means "keep"
// for that field only.
function samplingDefaultsForModel(model) {
  const spec = baseSpec(model?.base);
  if (!spec) return null;
  const name = (model.name || '').toLowerCase();
  for (const v of (spec.variant_defaults || [])) {
    if (v && v.substring && name.includes(v.substring)) {
      return { steps: v.steps ?? null, cfg: v.cfg ?? null };
    }
  }
  if (spec.default_steps != null || spec.default_cfg != null) {
    return { steps: spec.default_steps ?? null, cfg: spec.default_cfg ?? null };
  }
  return null;
}

// Default value for the per-model "No CFG (0)" checkbox when registering a
// new model: true when "turbo" appears in the model name or source, OR when
// the base's cfg_locked variant_defaults match the name — the generic rule
// that makes the non-turbo distilled FLUX.2 Klein -4b/-9b rows default to
// locked (diffusers-ui-2xi.6).
function defaultCfgLockedForName(name, source = '', base = null) {
  if (/turbo/i.test(`${name || ''} ${source || ''}`)) return true;
  return cfgLockedValueFor(base, name) !== 0 || _hasLockedRow(base, name);
}

// True when the base has a cfg_locked VariantDefault matching the name whose
// locked value IS 0 (a name like "…4b" locked to 0 would otherwise fall
// through the !== 0 check above). Kept separate so the two rules stay honest.
function _hasLockedRow(base, name) {
  const spec = baseSpec(base);
  const n = (name || '').toLowerCase();
  if (!spec || !n) return false;
  for (const v of (spec.variant_defaults || [])) {
    if (v && v.substring && n.includes(v.substring)) return !!v.cfg_locked;
  }
  return false;
}

// CFG value a model MUST run with, or null = user's choice. Mirrors backend
// cfg_constraint_for: an explicit boolean `model.cfg_locked` (set via the
// Models tab checkbox) is authoritative — false unlocks even if the name
// contains "turbo", true locks to the matching variant's cfg (or 0). Legacy
// model objects without a boolean `cfg_locked` fall back to the BaseSpec
// `variant_defaults` substring check (diffusers-ui-zqz).
function cfgLockForModel(model) {
  if (!model) return null;
  const spec = baseSpec(model.base);
  const name = (model.name || '').toLowerCase();
  let variantCfg = null;
  if (spec && name) {
    for (const v of (spec.variant_defaults || [])) {
      if (v && v.substring && name.includes(v.substring)) {
        if (v.cfg_locked) variantCfg = v.cfg ?? 0;
        break;
      }
    }
  }
  if (typeof model.cfg_locked === 'boolean') {
    return model.cfg_locked ? (variantCfg ?? 0) : null;
  }
  return variantCfg;
}

// Value an explicit cfg_locked pins for this base + model NAME — mirrors the
// backend cfg_constraint_for fallback (matching locked row → its cfg, anything
// else → 0). The locked CFG is not always 0: distilled FLUX.2 Klein rows bake
// guidance at 1.0 (diffusers-ui-2xi.6).
function cfgLockedValueFor(base, name) {
  const spec = baseSpec(base);
  const n = (name || '').toLowerCase();
  if (spec && n) {
    for (const v of (spec.variant_defaults || [])) {
      if (v && v.substring && n.includes(v.substring)) {
        return v.cfg_locked ? (v.cfg ?? 0) : 0;
      }
    }
  }
  return 0;
}

// Label for the per-model "No CFG (0)" checkbox, generalised to any locked
// value (diffusers-ui-2xi.6): the classic turbo case keeps reading
// "No CFG (0)"; a non-zero lock (Klein 4B/9B → 1) says "CFG locked (1)" so the
// control never advertises a value the model will not run at.
function cfgLockLabelFor(base, name) {
  const v = cfgLockedValueFor(base, name);
  return v === 0 ? 'No CFG (0)' : `CFG locked (${+v})`;
}

// Samplers a base can actually run, preference-ordered — index 0 is the default
// the Generate panel selects (and that enqueue_batch fills in server-side when
// the field is omitted). The list is DECLARED per base in backend/model_registry/
// bases.py and served as `allowed_samplers`; null means "no restriction known"
// (unknown base, or an SD-family base that runs every epsilon sampler), so the
// caller falls back to its own full list. The schedulerSwap fallback mirrors the
// rule that existed before the backend declared this: a base that keeps its
// serialized scheduler only understands the euler flow-match family.
const FALLBACK_FLOW_MATCH_SAMPLERS = ['euler_flowmatch_dynshift', 'euler_flowmatch_shift1', 'euler_flowmatch_shift8'];

function samplersForBase(base) {
  const spec = baseSpec(base);
  if (!spec) return null;
  if (Array.isArray(spec.allowed_samplers) && spec.allowed_samplers.length) {
    return spec.allowed_samplers.slice();
  }
  return spec.capabilities?.schedulerSwap
    ? null
    : FALLBACK_FLOW_MATCH_SAMPLERS.slice();
}

function defaultSamplerForBase(base) {
  return samplersForBase(base)?.[0] ?? null;
}

const _QUANT_LABELS = {
  fp8_int8: 'FP8 transformer + INT8 text encoder (TorchAO)',
  int8: 'INT8 (8-bit)',
  int4: 'INT4 (4-bit)',
};

// Allowed quantization options for *base* as [{ value, label }], always
// starting with None (''). Driven by BaseSpec.allowed_quantizations from
// GET /api/v2/models/bases (diffusers-ui-dok.2).
function quantizationOptionsForBase(base) {
  const spec = baseSpec(base);
  const caps = baseCapabilities(base);
  if (!caps.quantization) return [{ value: '', label: 'None' }];
  const allowed = Array.isArray(spec?.allowed_quantizations)
    ? spec.allowed_quantizations
    : ['int8', 'int4'];
  return [
    { value: '', label: 'None' },
    ...allowed.map(q => ({ value: q, label: _QUANT_LABELS[q] || q.toUpperCase() })),
  ];
}

// Clamp and snap a requested frame count to the base's legal cadence
// `frameStep * k + frameOffset` (e.g. 4k + 1 for Wan).
function snapVideoFrames(n, caps = null) {
  const step = Math.max(1, Number(caps?.frameStep) || 4);
  const offset = Math.max(1, Number(caps?.frameOffset) || 1);
  const fallback = Number(caps?.defaultFrames) || 49;
  const parsed = Number(n);
  if (!Number.isFinite(parsed) || parsed < offset) return offset;
  const k = Math.max(0, Math.round((parsed - offset) / step));
  return k * step + offset;
}

// Format video duration string from numFrames and fps, e.g. '2.0s'.
function formatVideoDuration(numFrames, fps) {
  const f = Number(numFrames);
  const r = Number(fps);
  if (!Number.isFinite(f) || !Number.isFinite(r) || f < 1 || r <= 0) return '';
  return `${(Math.max(0, f - 1) / r).toFixed(1)}s`;
}

setBaseSpecs(null);

// Mirror app.js's `window.app = app` pattern: as a classic <script> these are
// global anyway; the explicit assignments also make them visible when the
// vitest modules import this file.
window.DEFAULT_SD_CAPS = DEFAULT_SD_CAPS;
window.setBaseSpecs = setBaseSpecs;
window.getBaseSpecs = getBaseSpecs;
window.baseSpec = baseSpec;
window.baseCapabilities = baseCapabilities;
window.guessBaseFromId = guessBaseFromId;
window.samplingDefaultsForModel = samplingDefaultsForModel;
window.defaultCfgLockedForName = defaultCfgLockedForName;
window.cfgLockForModel = cfgLockForModel;
window.cfgLockedValueFor = cfgLockedValueFor;
window.cfgLockLabelFor = cfgLockLabelFor;
window.samplersForBase = samplersForBase;
window.defaultSamplerForBase = defaultSamplerForBase;
window.quantizationOptionsForBase = quantizationOptionsForBase;
window.snapVideoFrames = snapVideoFrames;
window.formatVideoDuration = formatVideoDuration;
window.FALLBACK_FLOW_MATCH_SAMPLERS = FALLBACK_FLOW_MATCH_SAMPLERS;
