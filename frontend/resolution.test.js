import { describe, it, expect, beforeEach } from 'vitest';
import './persist.js';
import './bases.js';
import './app.js';

beforeEach(() => {
  localStorage.clear();
  window.setBaseSpecs(null);
});

describe('resolution & aspect ratio controls', () => {
  it('recomputes both width and height from total pixel count on dropdown selection without changing link state', () => {
    const c = window.app();
    c.width = 1024;
    c.height = 1024;
    c.resolutionStep = 8;
    c.lockAspectRatio = false;

    c.onAspectRatioSelect('16:9');
    expect(c.width).toBe(1368);
    expect(c.height).toBe(768);
    expect(c.selectedAspectRatio).toBe('16:9');
    expect(c._aspectRatioValue).toBeCloseTo(16 / 9, 6);
    // Leaves link state untouched
    expect(c.lockAspectRatio).toBe(false);

    // Switching to 9:16 preserves pixel count symmetrically
    c.lockAspectRatio = true;
    c.onAspectRatioSelect('9:16');
    expect(c.width).toBe(768);
    expect(c.height).toBe(1368);
    expect(c.selectedAspectRatio).toBe('9:16');
    expect(c._aspectRatioValue).toBeCloseTo(9 / 16, 6);
    expect(c.lockAspectRatio).toBe(true);
  });

  it('keeps link state and dimensions unchanged when selecting custom', () => {
    const c = window.app();
    c.width = 800;
    c.height = 600;
    c.lockAspectRatio = true;
    c._aspectRatioValue = 4 / 3;

    c.onAspectRatioSelect('custom');
    expect(c.width).toBe(800);
    expect(c.height).toBe(600);
    expect(c.lockAspectRatio).toBe(true);
    expect(c._aspectRatioValue).toBeCloseTo(4 / 3, 6);
  });

  it('when linked, arrow stepping immediately updates the other dimension without ratio drift', () => {
    const c = window.app();
    c.resolutionStep = 8;
    c.width = 1024;
    c.height = 1024;
    c.onAspectRatioSelect('16:9'); // 1368x768, exact ratio 16/9
    c.lockAspectRatio = true;

    c.onWidthFocus();
    c.onWidthStep(1);
    expect(c.width).toBe(1376);
    expect(c.height).toBe(776); // round(1376 / (16/9) / 8) * 8 = 776
    expect(c._aspectRatioValue).toBeCloseTo(16 / 9, 6);

    c.onWidthStep(-1);
    expect(c.width).toBe(1368);
    expect(c.height).toBe(768);
    expect(c._aspectRatioValue).toBeCloseTo(16 / 9, 6);
  });

  it('when linked, typing commits on blur or Enter and updates the other dimension', () => {
    const c = window.app();
    c.resolutionStep = 8;
    c.width = 1024;
    c.height = 512;
    c._aspectRatioValue = 2;
    c.lockAspectRatio = true;

    // Commit via Enter
    c.onWidthFocus();
    c.width = 768;
    c.onWidthCommit();
    expect(c.width).toBe(768);
    expect(c.height).toBe(384);

    // Subsequent blur after Enter is a no-op
    c.onWidthBlur();
    expect(c.width).toBe(768);
    expect(c.height).toBe(384);

    // Commit via blur on height
    c.onHeightFocus();
    c.height = 512;
    c.onHeightBlur();
    expect(c.height).toBe(512);
    expect(c.width).toBe(1024);
  });

  it('restores pre-focus dimension when blurred with empty or invalid input', () => {
    const c = window.app();
    c.resolutionStep = 8;
    c.width = 1024;
    c.height = 768;
    c.lockAspectRatio = true;
    c._aspectRatioValue = 4 / 3;

    c.onWidthFocus();
    c.width = '';
    c.onWidthBlur();
    expect(c.width).toBe(1024);
    expect(c.height).toBe(768);
  });

  it('when unlinked, manual edit stores exact ratio and selects custom with nearest label without snapping', () => {
    const c = window.app();
    c.resolutionStep = 8;
    c.width = 1024;
    c.height = 1024;
    c.lockAspectRatio = false;

    c.onWidthFocus();
    c.width = 800;
    c.onWidthBlur();

    // Did NOT snap height or width to 4:5
    expect(c.width).toBe(800);
    expect(c.height).toBe(1024);
    expect(c._aspectRatioValue).toBeCloseTo(800 / 1024, 6);
    expect(c.selectedAspectRatio).toBe('custom');
    expect(c.customAspectRatioLabel()).toBe('Custom (~4∶5)');

    // Linking now uses the exact stored ratio 800/1024
    c.toggleLockAspectRatio();
    expect(c.lockAspectRatio).toBe(true);
    expect(c._aspectRatioValue).toBeCloseTo(800 / 1024, 6);

    c.onWidthFocus();
    c.width = 400;
    c.onWidthBlur();
    expect(c.width).toBe(400);
    expect(c.height).toBe(512);
  });

  it('when unlinked, arrow stepping also stores exact ratio and updates dropdown', () => {
    const c = window.app();
    c.resolutionStep = 8;
    c.width = 512;
    c.height = 512;
    c.lockAspectRatio = false;

    c.onWidthStep(1);
    expect(c.width).toBe(520);
    expect(c.height).toBe(512);
    expect(c._aspectRatioValue).toBeCloseTo(520 / 512, 6);
    expect(c.selectedAspectRatio).toBe('custom');
    expect(c.customAspectRatioLabel()).toBe('Custom (~1∶1)');
  });

  it('snapToNearestAspectRatio snaps custom dimensions to the nearest preset preserving pixel count', () => {
    const c = window.app();
    c.resolutionStep = 8;
    c.width = 800;
    c.height = 592;
    c.lockAspectRatio = false;
    c._syncAspectRatioSelection(800, 592);
    expect(c.selectedAspectRatio).toBe('custom');
    expect(c.customAspectRatioLabel()).toBe('Custom (~4∶3)');

    c.snapToNearestAspectRatio();
    expect(c.selectedAspectRatio).toBe('4:3');
    expect(c.width).toBe(792);
    expect(c.height).toBe(592);
    expect(c.lockAspectRatio).toBe(false);
  });

  it('unlinking preserves the stored aspect ratio and dropdown selection', () => {
    const c = window.app();
    c.width = 1024;
    c.height = 1024;
    c.onAspectRatioSelect('16:9');
    c.lockAspectRatio = true;

    c.toggleLockAspectRatio();
    expect(c.lockAspectRatio).toBe(false);
    expect(c.selectedAspectRatio).toBe('16:9');
    expect(c._aspectRatioValue).toBeCloseTo(16 / 9, 6);
  });

  it('swapDimensions swaps width/height and inverts stored aspect ratio', () => {
    const c = window.app();
    c.resolutionStep = 8;
    c.width = 1024;
    c.height = 1024;
    c.onAspectRatioSelect('16:9'); // 1368x768
    c.lockAspectRatio = true;

    c.swapDimensions();
    expect(c.width).toBe(768);
    expect(c.height).toBe(1368);
    expect(c._aspectRatioValue).toBeCloseTo(9 / 16, 6);
    expect(c.selectedAspectRatio).toBe('9:16');

    // Subsequent linked edit follows the inverted 9:16 ratio
    c.onWidthStep(1);
    expect(c.width).toBe(776);
    expect(c.height).toBe(1376);
  });

  it('persists and restores exact aspectRatioValue across sessions', () => {
    const c = window.app();
    c.width = 800;
    c.height = 1024;
    c.lockAspectRatio = false;
    c._aspectRatioValue = 800 / 1024;
    c._persistUiState(true);

    const c2 = window.app();
    c2._restoreUiState();
    expect(c2.width).toBe(800);
    expect(c2.height).toBe(1024);
    expect(c2._aspectRatioValue).toBeCloseTo(800 / 1024, 6);
    expect(c2.selectedAspectRatio).toBe('custom');
    expect(c2.customAspectRatioLabel()).toBe('Custom (~4∶5)');
  });
});
