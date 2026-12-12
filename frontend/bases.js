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
  quantization: false, trainedNull: false,
};

// Same shape as one spec_to_public_dict() row from /api/v2/models/bases,
// ordered specificity-first like the backend registry.
const FALLBACK_BASE_SPECS = [
  { id: 'sana', label: 'SANA', badge_label: 'sana', name_patterns: ['sana'],
    capabilities: { resolutionStep: 32, preview: 'sana', schedulerSwap: true,
                    stepCallback: true, compel: true, cfgRescale: false,
                    img2img: true, loras: true, merges: true, quantization: true,
                    // SANA's training CFG-drop used the transformer's y_embedding
                    // buffer, so the Generate panel offers the null switch
                    // (diffusers-ui-gs7).
                    trainedNull: true } },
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
