/* Video modality capability helpers, frame snapping & Generate panel state (diffusers-ui-dok.2). */
import { describe, it, expect, beforeEach } from 'vitest';
import './persist.js';
import './bases.js';
import './app.js';
import './gallery.js';

const VIDEO_SPECS = [
  {
    id: 'wan22_5b',
    label: 'Wan 2.2 5B (TI2V)',
    badge_label: 'Wan 2.2 5B',
    name_patterns: ['wan2.2-ti2v-5b'],
    default_steps: 40,
    default_cfg: 5.0,
    allowed_samplers: ['euler_flowmatch_dynshift'],
    allowed_quantizations: ['int8', 'fp8_int8'],
    capabilities: {
      ...window.DEFAULT_SD_CAPS,
      resolutionStep: 32,
      preview: null,
      schedulerSwap: false,
      compel: false,
      cfgRescale: false,
      img2img: true,
      img2imgImpl: 'first_frame',
      quantization: true,
      mediaType: 'video',
      frameStep: 4,
      frameOffset: 1,
      defaultFrames: 49,
      defaultFps: 24,
    },
  },
  {
    id: 'sdxl',
    label: 'SDXL',
    badge_label: 'sdxl',
    name_patterns: ['sdxl'],
    allowed_quantizations: [],
    capabilities: { ...window.DEFAULT_SD_CAPS },
  },
];

describe('video capability helpers (dok.2)', () => {
  beforeEach(() => window.setBaseSpecs(VIDEO_SPECS));

  it('snaps frame counts to 4k + 1', () => {
    const caps = window.baseCapabilities('wan22_5b');
    expect(window.snapVideoFrames(49, caps)).toBe(49);
    expect(window.snapVideoFrames(48, caps)).toBe(49);
    expect(window.snapVideoFrames(50, caps)).toBe(49);
    expect(window.snapVideoFrames(51, caps)).toBe(53);
    expect(window.snapVideoFrames(0, caps)).toBe(1);
    expect(window.snapVideoFrames(-5, caps)).toBe(1);
    expect(window.snapVideoFrames(121, caps)).toBe(121);
  });

  it('formats video duration readout', () => {
    expect(window.formatVideoDuration(49, 24)).toBe('2.0s');
    expect(window.formatVideoDuration(81, 16)).toBe('5.0s');
    expect(window.formatVideoDuration(17, 24)).toBe('0.7s');
    expect(window.formatVideoDuration(0, 24)).toBe('');
  });

  it('exposes fp8_int8 and omits int4 for Wan quantization options', () => {
    const wanOpts = window.quantizationOptionsForBase('wan22_5b');
    expect(wanOpts.map(o => o.value)).toEqual(['', 'int8', 'fp8_int8']);
    expect(wanOpts.find(o => o.value === 'fp8_int8').label).toContain('FP8');
    expect(wanOpts.find(o => o.value === 'int4')).toBeUndefined();
  });

  it('adapts Generate panel state, strength visibility, and enqueue payload on model switch', () => {
    const vm = window.app();
    vm.models = [
      { key: 'm-sdxl', name: 'SDXL', base: 'sdxl' },
      { key: 'm-wan', name: 'Wan 2.2 5B', base: 'wan22_5b' },
    ];
    vm._syncAspectRatioSelection = () => {};

    // Start on SDXL
    vm.selectModel('m-sdxl');
    expect(vm.genCaps().mediaType).toBe('image');
    expect(vm.img2imgStrengthApplies()).toBe(true);
    expect(vm._buildEnqueueBody().batch.num_frames).toBeUndefined();

    // Switch to Wan 2.2 5B
    vm.width = 500;
    vm.height = 500;
    vm.numFrames = 50; // invalid 4k+1
    vm.selectModel('m-wan');
    expect(vm.genCaps().mediaType).toBe('video');
    expect(vm.img2imgStrengthApplies()).toBe(false);
    expect(vm.width % 32).toBe(0);
    expect(vm.height % 32).toBe(0);
    expect(vm.numFrames).toBe(49);
    expect(vm.fps).toBe(24);
    expect(vm.steps).toBe(40);
    expect(vm.cfg).toBe(5.0);

    // Enqueue payload carries num_frames and fps
    const body = vm._buildEnqueueBody();
    expect(body.batch.num_frames).toBe(49);
    expect(body.batch.fps).toBe(24);

    // Stepping frames moves by 4
    vm.stepNumFrames(1);
    expect(vm.numFrames).toBe(53);
    vm.stepNumFrames(-1);
    expect(vm.numFrames).toBe(49);

    // Resolution preset snaps cleanly to 32px multiples
    vm.setVideoResolutionPreset(832, 480);
    expect(vm.width).toBe(832);
    expect(vm.height).toBe(480);
  });
});

describe('gallery & main viewer video playback (dok.3)', () => {
  it('detects video items, formats badge, handles hover enter/leave, and guards img2img actions', () => {
    const g = window.gallery();
    const vid = { image_name: 'clip.mp4', media_type: 'video', num_frames: 49, fps: 24 };
    const img = { image_name: 'still.png', media_type: 'image' };
    g.images = [vid, img];

    expect(g.isVideoItem(vid)).toBe(true);
    expect(g.isVideoItem(img)).toBe(false);
    expect(g.videoBadgeText(vid)).toBe('▶ 2.0s');
    expect(g.videoBadgeText(img)).toBe('');

    g.onThumbMouseEnter(img);
    expect(g.hoveredVideoName).toBe(null);

    g.onThumbMouseEnter(vid);
    expect(g.hoveredVideoName).toBe('clip.mp4');

    let paused = false;
    const fakeEl = {
      querySelector: () => ({
        pause: () => { paused = true; },
        currentTime: 1.5,
        removeAttribute: () => {},
        load: () => {},
      }),
    };
    g.onThumbMouseLeave(vid, fakeEl);
    expect(paused).toBe(true);
    expect(g.hoveredVideoName).toBe(null);

    g.selectedImageNames = ['clip.mp4'];
    expect(g.selectedFirstIsVideo()).toBe(true);
    g.selectedImageNames = ['still.png'];
    expect(g.selectedFirstIsVideo()).toBe(false);
  });

  it('switches main viewer to video mode for .mp4 items and yields to live preview', () => {
    const vm = window.app();
    let loaded = false;
    vm.$refs = {
      mainVideo: {
        pause: () => {},
        currentTime: 0,
        load: () => { loaded = true; },
        play: () => Promise.resolve(),
      },
    };
    vm.$nextTick = (fn) => fn();

    vm.selectedImageMeta = { image_name: 'clip.mp4', media_type: 'video', num_frames: 49, fps: 24 };
    vm._loadAndShowImage('clip.mp4');
    expect(vm.displaySrc).toBe('/api/v1/images/i/clip.mp4/full');
    expect(vm.isVideoDisplayActive()).toBe(true);
    expect(loaded).toBe(true);

    // Live preview takes precedence over video player
    vm.isGenerating = true;
    vm.showPreview = true;
    vm._previewDataUrl = 'data:image/jpeg;base64,abc';
    vm.displaySrc = vm._previewDataUrl;
    expect(vm.isVideoDisplayActive()).toBe(false);
  });
});

