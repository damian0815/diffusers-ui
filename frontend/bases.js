// JS mirror of backend/pipeline/capabilities.py — when a row changes there, change
// the row here too. The backend hard-fails on unknown bases; here an unknown base
// falls back to the SD-family row, which matches what the old
// `base === 'sana' ? 32 : 8` ternary effectively did for every non-SANA base.
const BASE_CAPABILITIES = {
  'sd-1': {
    resolutionStep: 8, preview: 'sd1', schedulerSwap: true, stepCallback: true,
    compel: true, cfgRescale: true, img2img: true, loras: true, merges: false,
    quantization: false,
  },
  'sd-2': {
    resolutionStep: 8, preview: 'sd1', schedulerSwap: true, stepCallback: true,
    compel: true, cfgRescale: true, img2img: true, loras: true, merges: false,
    quantization: false,
  },
  'sdxl': {
    resolutionStep: 8, preview: 'sdxl', schedulerSwap: true, stepCallback: true,
    compel: true, cfgRescale: true, img2img: true, loras: true, merges: false,
    quantization: false,
  },
  'sana': {
    resolutionStep: 32, preview: 'sana', schedulerSwap: true, stepCallback: true,
    compel: true, cfgRescale: false, img2img: true, loras: true, merges: true,
    quantization: true,
  },
  'krea2': {
    resolutionStep: 16, preview: null, schedulerSwap: false, stepCallback: true,
    compel: false, cfgRescale: false, img2img: false, loras: false, merges: false,
    quantization: false,
  },
  'openmoss': {
    resolutionStep: 16, preview: null, schedulerSwap: false, stepCallback: false,
    compel: false, cfgRescale: false, img2img: false, loras: false, merges: false,
    quantization: true,
  },
};

function baseCapabilities(base) {
  return BASE_CAPABILITIES[base] || BASE_CAPABILITIES['sd-1'];
}

// Mirror app.js's `window.app = app` pattern: as a classic <script> these are
// global anyway; the explicit assignment also makes them visible when the
// vitest modules import this file.
window.baseCapabilities = baseCapabilities;
window.BASE_CAPABILITIES = BASE_CAPABILITIES;
