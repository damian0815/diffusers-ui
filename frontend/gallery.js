/* frontend/gallery.js — Gallery panel Alpine.js component */

const GALLERY_STATE_KEY = 'diffusers-ui:gallery-state';
const GALLERY_VIEW_HISTORY_KEY = 'diffusers-ui:view-history';

// The seven "Match by" checkboxes of comparison mode (COMPARISON_GALLERY_MODE.md §3.4).
// `id` doubles as the canonical API field name; `model` maps to model_key server-side.
const COMPARE_FIELD_OPTIONS = [
  { id: 'prompt', label: 'Prompt' },
  { id: 'negative_prompt', label: 'Negative prompt' },
  { id: 'seed', label: 'Seed' },
  { id: 'width', label: 'Width' },
  { id: 'height', label: 'Height' },
  { id: 'cfg', label: 'CFG' },
  { id: 'model', label: 'Model' },
];

const COMPARE_DEFAULT_FIELDS = ['prompt', 'negative_prompt', 'seed', 'width', 'height', 'cfg'];

function gallery() {
  return {
    galleries: [],
    selectedBoardId: null,
    images: [],
    search: '',
    sortBy: 'request_serial_number',
    sortDir: 'desc',
    starredFirst: false,
    showOptions: false,
    startOffset: 0,
    offset: 0,
    limit: 50,
    total: 0,
    loading: false,
    loadingPrev: false,
    hasMore: true,
    selectedImageName: null,
    hoveredVideoName: null,   // currently hovered video tile (plays inline <video>)
    thumbsPerRow: 3,
    _dragSrcIdx: null,

    // ── Sidebar modes ('browse' | 'search' | 'history' | 'compare') ──────
    mode: 'browse',
    globalSearchQuery: '',
    _globalSearchToken: 0,
    historyNames: [],               // raw chronological view history from app()
    _historyMetaCache: {},          // image_name → lightweight metadata seen in session
    compareModelsPersisted: false,  // set by _restoreGalleryUiState; true iff a saved selection
                                    //   exists — switches §3.2-A (first entry) vs §3.2-B (later)
    compareRef: null,               // image_name of the reference image
    compareFields: [...COMPARE_DEFAULT_FIELDS],  // 'model' unchecked by default (§2.3)
    compareModels: [],              // model_keys checked (persisted; §3.2 rules)
    compareKnownModels: [],         // model_keys seen at last compare-mode entry (persisted;
                                    //   its absence in the blob marks "first entry ever")
    compareAllModels: [],           // [{model_key, model_name, image_count, last_used, registered}]
    compareConfig: { matchOpen: true, modelsOpen: true },  // collapsible groups
    compareLoading: false,
    _compareReloadTimer: null,      // debounced WS-triggered reload handle
    compareFieldOptions: COMPARE_FIELD_OPTIONS,  // x-for can't see top-level consts

    // ── Multi-select ─────────────────────────────────────────────────────
    selectedImageNames: [],   // all highlighted thumbnails
    _lastClickIdx: null,      // anchor for shift-range
    _moving: false,

    // ── Navigation state ─────────────────────────────────────────────────
    _isNavigating: false,     // true while jumping to a specific offset/image
    _jumpToken: 0,            // jumpToImage stale-run guard (bumped per jump)
    _thumbObserver: null,     // lazy-loads thumbnail <img>s only when entering #gallery-contents
    _deferThumbObserve: false,// pauses thumb observation during prepend until scrollTop is restored
    _pendingThumbs: [],       // <img> elements queued while _deferThumbObserve is true

    // ── Bookmarks (server-side, scoped to the current board) ─────────────
    lastViewedImage: null,    // implicit bookmark: image dict of last browse selection
    bookmarkItems: [],        // explicit bookmarks: image dicts, serial desc
    _lastViewedSaveTimer: null,

    // ── Context menu ─────────────────────────────────────────────────────
    ctxMenu: { open: false, x: 0, y: 0 },

    // ── Move modal ───────────────────────────────────────────────────────
    moveModal: { open: false, targetBoardId: null },
    // Last gallery the user moved images to. `moveModal.targetBoardId` is
    // reset on every open, so the remembered destination lives here and is
    // pre-selected (when still valid) by openMoveModal().
    _moveTargetBoardId: null,

    // ── Regenerate modal ────────────────────────────────────────────────
    regenModal: {
      open: false,
      selectedModelKey: null,
      priority: false,   // checked → enqueue at rank 2 (ahead of rank-1 work)
      _enqueuing: false,
      _progress: null,   // null | { done: 0, total: 0 }
    },
    availableModels: [],

    _notifyGalleriesUpdated() {
      window.dispatchEvent(new CustomEvent('galleries-updated', {
        detail: { galleries: this.galleries },
      }));
    },

    _notifyBoardChanged() {
      window.dispatchEvent(new CustomEvent('board-changed', {
        detail: { boardId: this.selectedBoardId },
      }));
      // Also notify the app panel so its targetBoardId stays in sync
      window.dispatchEvent(new CustomEvent('board-changed', {
        detail: { boardId: this.selectedBoardId },
      }));
    },

    async init() {
      this._restoreGalleryUiState();
      await this.loadGalleries();
      this._notifyBoardChanged();
      this.$watch('selectedBoardId', () => {
        this._notifyBoardChanged();
      });

      for (const f of ['selectedBoardId', 'search', 'sortBy', 'sortDir', 'starredFirst', 'thumbsPerRow',
                       'compareFields', 'compareModels', 'compareKnownModels', 'compareConfig',
                       '_moveTargetBoardId']) {
        this.$watch(f, () => this._persistGalleryUiState());
      }
      window.addEventListener('pagehide', () => this._persistGalleryUiState(true));

      this.setupInfiniteScroll();
      this.setupArrowNav();
      window.addEventListener('image-completed', (e) => {
        this.prependImage(e.detail.imageName);
      });
      window.addEventListener('ws-gallery-event', (e) => {
        this._handleWsEvent(e.detail);
      });
      window.addEventListener('image-star-updated', (e) => {
        const { imageName, starred } = e.detail || {};
        if (!imageName) return;
        const img = this.images.find(i => i.image_name === imageName);
        if (img) img.starred = starred;
        if (this._historyMetaCache[imageName]) {
          this._historyMetaCache[imageName].starred = starred;
        }
      });
      this.$watch('images', (imgs) => {
        window.dispatchEvent(new CustomEvent('gallery-first-image-changed', {
          detail: { imageName: imgs[0]?.image_name ?? null },
        }));
      });

      // Navigate to a specific gallery and select an image (from info overlay).
      // jumpToImage loads pages until the target is found, then assigns all at
      // once so partial thumbnails are never rendered mid-search.
      window.addEventListener('navigate-board', async (e) => {
        const { boardId, imageName } = e.detail;
        if (!boardId || !imageName) return;
        await this.jumpToImage(imageName, { boardId, switchBoard: true });
      });

      // Receive models list from app component
      window.addEventListener('receive-models-list', (e) => {
        this.availableModels = e.detail.models;
      });

      // Keep the History tab in sync with app()'s view history
      window.addEventListener('view-history-updated', (e) => {
        this.historyNames = Array.isArray(e.detail?.items) ? e.detail.items : [];
        if (this.mode === 'history') this._renderHistoryGrid();
      });

      // Close context menu on any outside click; Escape closes both menu + modal
      window.addEventListener('click', () => { this.ctxMenu.open = false; });
      window.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          this.ctxMenu.open = false;
          if (this.regenModal.open) { this.closeRegenerateModal(); return; }
          this.moveModal.open = false;
        }
      });
    },

    async loadGalleries() {
      try {
        const resp = await fetch('/api/v1/boards/');
        if (!resp.ok) return;
        this.galleries = await resp.json();
        this._notifyGalleriesUpdated();
        if (this.galleries.length > 0) {
          if (!this.galleries.some(g => g.board_id === this.selectedBoardId)) {
            this.selectedBoardId = this.galleries[0].board_id;
          }
          await this.openGallery(this.selectedBoardId);
        }
      } catch (e) {}
    },

    onBoardChange() {
      this.$dispatch('select-image', { imageName: null });
      this.selectedImageName = null;
      this._clearSelection();
      this.openGallery(this.selectedBoardId);
    },

    async resetAndLoad() {
      this.images = []; this.startOffset = 0; this.offset = 0; this.total = 0; this.hasMore = true;
      await this.loadMore();
    },

    async selectGallery(boardId) {
      this.selectedBoardId = boardId;
      this.$dispatch('select-image', { imageName: null });
      this.selectedImageName = null;
      this._clearSelection();
      await this.openGallery(boardId);
    },

    // Fetch the current board's bookmark payload into lastViewedImage /
    // bookmarkItems. Tolerates failures (keeps the previous values) and
    // ignores a response for a board that is no longer open.
    async _loadBookmarks(boardId = this.selectedBoardId) {
      if (!boardId) return;
      try {
        const resp = await fetch(`/api/v1/images/bookmarks?board_id=${encodeURIComponent(boardId)}`);
        if (!resp.ok) return;
        const data = await resp.json();
        if (boardId !== this.selectedBoardId) return;   // switched while fetching
        this.lastViewedImage = data.last_viewed ?? null;
        this.bookmarkItems = data.items ?? [];
      } catch (_) { /* keep the previous values */ }
    },

    // Single entry point for "the panel now shows board boardId": fetch the
    // board's bookmark payload, then jump to the implicit last-viewed image
    // (or load the first page when there is nothing to restore).
    async openGallery(boardId) {
      // Reset the previous board's state first so stale rows never flash.
      this.lastViewedImage = null;
      this.bookmarkItems = [];
      await this._loadBookmarks(boardId);
      const target = this._pickRestoreTarget(
        this.lastViewedImage?.image_name ?? null, this._loadGalleryState(boardId));
      if (this.mode === 'browse' && target) {
        await this.jumpToImage(target, { boardId });
      } else {
        await this.resetAndLoad();
      }
    },

    // Server-side pointer wins; the legacy gallery-state:<board> localStorage
    // blob is only a one-time fallback for pre-server bookmarks.
    _pickRestoreTarget(serverTarget, legacyState) {
      return serverTarget || legacyState?.selectedImageName || null;
    },

    // Migration-only READ of the legacy per-board selection blobs written by
    // older versions (key gallery-state:<boardId>). Nothing writes or deletes
    // these keys any more — the server-side last-viewed bookmark replaced
    // them; this fallback exists so pre-existing positions keep working.
    _loadGalleryState(boardId) {
      if (!boardId) return null;
      try {
        const raw = localStorage.getItem(`gallery-state:${boardId}`);
        return raw ? JSON.parse(raw) : null;
      } catch (_) { return null; }
    },

    _restoreGalleryUiState() {
      const saved = Persist.get(GALLERY_STATE_KEY, {});
      if (!saved || typeof saved !== 'object') return;
      if (typeof saved.selectedBoardId === 'string') this.selectedBoardId = saved.selectedBoardId;
      if (typeof saved.search === 'string')          this.search = saved.search;
      if (typeof saved.sortBy === 'string')          this.sortBy = saved.sortBy;
      if (typeof saved.sortDir === 'string')         this.sortDir = saved.sortDir;
      if (typeof saved.starredFirst === 'boolean')   this.starredFirst = saved.starredFirst;
      const cols = parseInt(saved.thumbsPerRow);
      if (cols >= 1 && cols <= 8) this.thumbsPerRow = cols;
      if (typeof saved['move:target'] === 'string') this._moveTargetBoardId = saved['move:target'];

      // Comparison mode (§5.1). `mode` itself is deliberately NOT persisted:
      // after reload there is no guaranteed reference image, so the panel
      // starts in browse mode; an ignore-mode rule also means a persisted
      // 'compare' value from a malformed blob is harmless.
      // A saved compare:models ARRAY — even empty — marks "not first entry ever".
      this.compareModelsPersisted = Array.isArray(saved['compare:models']);
      if (Array.isArray(saved['compare:models'])) {
        this.compareModels = saved['compare:models'].filter(k => typeof k === 'string');
      }
      if (Array.isArray(saved['compare:known'])) {
        this.compareKnownModels = saved['compare:known'].filter(k => typeof k === 'string');
      }
      if (Array.isArray(saved['compare:fields'])) {
        // Ignore names from a future/older field set so they can't poison state.
        const valid = COMPARE_FIELD_OPTIONS.map(o => o.id);
        const fields = saved['compare:fields'].filter(f => valid.includes(f));
        this.compareFields = fields.length ? fields : [...COMPARE_DEFAULT_FIELDS];
      }
      const groups = saved['compare:groups'];
      if (groups && typeof groups === 'object') {
        if (typeof groups.matchOpen === 'boolean')  this.compareConfig.matchOpen = groups.matchOpen;
        if (typeof groups.modelsOpen === 'boolean') this.compareConfig.modelsOpen = groups.modelsOpen;
      }
      const savedHistory = Persist.get(GALLERY_VIEW_HISTORY_KEY, null);
      if (savedHistory && Array.isArray(savedHistory.items)) {
        this.historyNames = savedHistory.items.filter(n => typeof n === 'string' && n.length > 0);
      }
    },

    _persistGalleryUiState(flush = false) {
      const state = {
        selectedBoardId: this.selectedBoardId,
        search: this.search,
        sortBy: this.sortBy,
        sortDir: this.sortDir,
        starredFirst: this.starredFirst,
        thumbsPerRow: this.thumbsPerRow,
        'move:target': this._moveTargetBoardId,
      };
      // The presence of `compare:models` in the blob is what marks "not the
      // first entry ever" (§3.2-A/B) — so the compare keys may only be written
      // once a selection actually exists (compareModelsPersisted is set by
      // _applyCompareSelection on first entry). Writing them unconditionally
      // from component defaults would make a pure-browsing session look
      // configured and flip the first entry to rule B.
      if (this.compareModelsPersisted) {
        state['compare:fields'] = this.compareFields;
        state['compare:models'] = this.compareModels;
        state['compare:known'] = this.compareKnownModels;
        state['compare:groups'] = this.compareConfig;
      }
      if (flush) Persist.flush(GALLERY_STATE_KEY, state);
      else Persist.setDebounced(GALLERY_STATE_KEY, state);
    },

    _clearSelection() {
      this.selectedImageNames = [];
      this._lastClickIdx = null;
    },

    // ── Sidebar tab switching ────────────────────────────────────────────

    async setMode(nextMode) {
      if (nextMode === this.mode) return;
      if (nextMode === 'compare') {
        // Reference = displayed image, else the first loaded image of the board (§2.2).
        const ref = this.selectedImageName || this.images[0]?.image_name;
        if (!ref) return;
        this.compareRef = ref;
        this.mode = 'compare';
        // Always re-fetch: counts/names change as models are used, renamed, installed.
        await this._loadComparisonModels();
        const anchorKey = await this._resolveAnchorKey(ref);
        this._applyCompareSelection(anchorKey);
        this.resetAndLoad();
        // Persist so the updated selection/known-keys land even if the user
        // touches no checkbox before exiting.
        this._persistGalleryUiState();
        return;
      }
      if (nextMode === 'search') {
        this.mode = 'search';
        this._globalSearchToken += 1;
        this.images = [];
        this.startOffset = 0;
        this.offset = 0;
        this.total = 0;
        this.hasMore = false;
        this.$nextTick(() => this.$refs.globalSearchInput?.focus());
        if (this.globalSearchQuery.trim()) {
          this.resetAndLoad();
        }
        return;
      }
      if (nextMode === 'history') {
        this.mode = 'history';
        this._globalSearchToken += 1;
        this._renderHistoryGrid();
        return;
      }
      // Default: 'browse'
      this.mode = 'browse';
      this._globalSearchToken += 1;
      this.resetAndLoad();
    },

    // ── Comparison mode (COMPARISON_GALLERY_MODE.md §5.1) ─────────────────

    async toggleCompareMode() {
      await this.setMode(this.mode === 'compare' ? 'browse' : 'compare');
    },

    async _loadComparisonModels() {
      try {
        const resp = await fetch('/api/v1/images/comparison_models');
        if (!resp.ok) return;
        const data = await resp.json();
        this.compareAllModels = data.models || [];
      } catch (_) { /* keep the previous list; selection degrades to anchor-only */ }
    },

    async _resolveAnchorKey(imageName) {
      // model_key of the reference image; loaded grid entries carry it, but if
      // the image isn't on the current page (e.g. after navigate-board) fetch metadata.
      const local = this.images.find(i => i.image_name === imageName);
      if (local?.model_key) return local.model_key;
      try {
        const resp = await fetch(`/api/v1/images/i/${imageName}/metadata`);
        if (resp.ok) return (await resp.json()).model_key || null;
      } catch (_) {}
      return null;
    },

    _applyCompareSelection(anchorKey) {
      // §3.2. A: first entry ever → anchor ∪ last two added (registry order).
      // §3.2. B: later entries → prune(persisted) ∪ {anchor} ∪ keys that are
      // new since the persisted known-keys snapshot (auto-check freshly
      // installed models once; manual unchecks of known models survive).
      const firstEntry = !this.compareModelsPersisted;
      const registeredKeys = this.compareAllModels
        .filter(m => m.registered).map(m => m.model_key);
      const lastTwoAdded = registeredKeys.slice(-2);
      const allKeys = this.compareAllModels.map(m => m.model_key);
      const dedupe = (list) => [...new Set(list.filter(k => k))];

      if (firstEntry) {
        this.compareModels = dedupe([anchorKey, ...lastTwoAdded]);
      } else {
        const kept = this.compareModels.filter(k => allKeys.includes(k));
        const newlyAdded = allKeys.filter(k => !this.compareKnownModels.includes(k));
        this.compareModels = dedupe([...kept, anchorKey, ...newlyAdded]);
      }
      this.compareKnownModels = allKeys;
      this.compareModelsPersisted = true;
    },

    onCompareConfigChanged() {
      // Any checkbox change re-queries the grid automatically (§2.4).
      this.resetAndLoad();
    },

    toggleCompareGroup(which) {
      // Replace (not mutate) so the compareConfig $watch fires and persists.
      this.compareConfig = { ...this.compareConfig, [which]: !this.compareConfig[which] };
      this._persistGalleryUiState();
    },

    compareSelectAllModels() {
      this.compareModels = this.compareAllModels.map(m => m.model_key);
      this.onCompareConfigChanged();
    },

    compareSelectNoneModels() {
      this.compareModels = [];
      this.onCompareConfigChanged();
    },

    _debouncedCompareReload() {
      // New generation may or may not match the current hash — re-query
      // instead of inserting optimistically (§2.8).
      if (this._compareReloadTimer) clearTimeout(this._compareReloadTimer);
      this._compareReloadTimer = setTimeout(() => {
        this._compareReloadTimer = null;
        if (this.mode === 'compare') this.resetAndLoad();
      }, 800);
    },

    async loadComparePage() {
      if (this.compareLoading) return;
      this.loading = true;
      this.compareLoading = true;
      try {
        const isFirstPage = this.offset === 0;
        const params = new URLSearchParams({
          reference: this.compareRef, offset: this.offset, limit: this.limit,
        });
        for (const f of this.compareFields) params.append('fields', f);
        for (const k of this.compareModels) params.append('models', k);
        const resp = await fetch(`/api/v1/images/compare?${params}`);
        if (!resp.ok) throw new Error(resp.statusText);
        const data = await resp.json();
        const batch = data.items;
        this._cacheImageMeta(batch);
        this.total = data.total;
        this.images.push(...batch);
        this.offset += batch.length;
        this.hasMore = batch.length === this.limit;
        // Highlight the reference like a normal selection on the first page
        // (replaces per-board restore in compare mode).
        if (isFirstPage && this.compareRef) {
          const idx = this.images.findIndex(i => i.image_name === this.compareRef);
          if (idx !== -1) this.selectImage(this.compareRef, idx);
        }
      } catch (e) {
      } finally {
        this.loading = false;
        this.compareLoading = false;
      }
    },

    // ── Global prompt search mode ────────────────────────────────────────

    toggleGlobalSearchMode() {
      this.setMode(this.mode === 'search' ? 'browse' : 'search');
    },

    exitGlobalSearchMode() {
      if (this.mode !== 'search') return;
      this.setMode('browse');
    },

    // ── Recently viewed history mode ─────────────────────────────────────

    _cacheImageMeta(items) {
      for (const img of items || []) {
        if (img?.image_name) this._historyMetaCache[img.image_name] = img;
      }
    },

    _renderHistoryGrid() {
      // Deduplicate newest-first so each thumbnail has a unique Alpine :key.
      const seen = new Set();
      const rows = [];
      for (let i = this.historyNames.length - 1; i >= 0; i--) {
        const name = this.historyNames[i];
        if (!name || seen.has(name)) continue;
        seen.add(name);
        const cached = this._historyMetaCache[name];
        rows.push(cached ? { ...cached } : { image_name: name, prompt: '', starred: false, bookmarked: false });
      }
      this.images = rows;
      this.total = rows.length;
      this.startOffset = 0;
      this.offset = rows.length;
      this.hasMore = false;
      this.loading = false;
    },

    clearHistory() {
      window.dispatchEvent(new CustomEvent('clear-view-history'));
    },

    onGlobalSearchInput() {
      this._globalSearchToken += 1;
      if (!this.globalSearchQuery.trim()) {
        this.images = [];
        this.offset = 0;
        this.total = 0;
        this.hasMore = false;
        this.loading = false;
        return;
      }
      this.resetAndLoad();
    },

    async loadGlobalSearchPage() {
      const q = this.globalSearchQuery.trim();
      if (!q) {
        this.hasMore = false;
        return;
      }
      const token = this._globalSearchToken;
      this.loading = true;
      try {
        const params = new URLSearchParams({
          q,
          offset: this.offset,
          limit: this.limit,
          sort_by: this.sortBy,
          sort_dir: this.sortDir,
        });
        if (this.starredFirst) params.set('starred_first', 'true');
        const resp = await fetch(`/api/v1/images/search?${params}`);
        if (!resp.ok) throw new Error(resp.statusText);
        const data = await resp.json();
        if (token !== this._globalSearchToken || this.mode !== 'search') return;
        const batch = data.items;
        this._cacheImageMeta(batch);
        this.total = data.total;
        this.images.push(...batch);
        this.offset += batch.length;
        this.hasMore = batch.length === this.limit;
      } catch (e) {
      } finally {
        if (token === this._globalSearchToken) this.loading = false;
      }
    },

    // ── Gallery position navigation ──────────────────────────────────────

    // Load pages from offset 0 until imageName is found, then select it and
    // scroll it into view; assign all loaded pages at once so partial
    // thumbnails are never rendered mid-search. with switchBoard the panel's
    // state is reset for the new board first (the old navigate-board flow).
    // Stale-run protection: a newer jump (or a board change) invalidates this
    // loop via _jumpToken, so its pages/selection are never applied late.
    async jumpToImage(imageName, { boardId = this.selectedBoardId, switchBoard = false } = {}) {
      if (!boardId || !imageName) return;
      const token = this._jumpToken = (this._jumpToken || 0) + 1;
      const stale = () => token !== this._jumpToken || this.selectedBoardId !== boardId;
      this._isNavigating = true;
      try {
        this.mode = 'browse';  // §3.6: board-scoped navigation always exits comparison mode
        if (switchBoard) {
          this.selectedBoardId = boardId;
          this.$dispatch('select-image', { imageName: null });
          this.selectedImageName = null;
          this._clearSelection();
          this.images = [];
          this.startOffset = 0;
          this.offset = 0;
          this.total = 0;
          this.hasMore = true;
        }

        const temp = [];
        let loadOff = 0;
        let found = false;
        while (!found) {
          let batch = null;
          try {
            const params = new URLSearchParams({
              board_id: boardId, offset: loadOff, limit: this.limit,
            });
            if (this.search) params.set('search', this.search);
            params.set('sort_by', this.sortBy);
            params.set('sort_dir', this.sortDir);
            if (this.starredFirst) params.set('starred_first', 'true');
            const resp = await fetch(`/api/v1/images/?${params}`);
            if (resp.ok) {
              const data = await resp.json();
              this.total = data.total;
              batch = data.items;
            }
          } catch (_) {}
          if (stale()) return;   // a newer jump/board owns the panel now
          if (!batch) break;     // fetch failed — fall back to page 1
          temp.push(...batch);

          const localIdx = batch.findIndex(i => i.image_name === imageName);
          if (localIdx !== -1) {
            found = true;
            this.images = temp;
            this.startOffset = 0;
            this.offset = loadOff + batch.length;
            this.hasMore = batch.length === this.limit;
            const globalIdx = loadOff + localIdx;
            this.selectImage(imageName, globalIdx);
            this.$nextTick(() => {
              document.querySelectorAll('.thumb-wrapper')[globalIdx]
                ?.scrollIntoView({ block: 'nearest' });
            });
            break;
          }
          loadOff += batch.length;
          if (batch.length < this.limit) break;
        }
        if (!found) {
          if (temp.length > 0) {
            // Image vanished (deleted/moved) or filters exclude it — show page 1.
            this.images = temp.slice(0, this.limit);
            this.startOffset = 0;
            this.offset = this.limit;
            this.hasMore = temp.length === this.limit;
          } else {
            if (stale()) return;
            this._isNavigating = false;   // let the fallback's loadMore run
            this.resetAndLoad();
          }
        }
      } finally {
        if (token === this._jumpToken) this._isNavigating = false;
      }
    },

    async jumpToOffset(offset) {
      if (this.loading || this.loadingPrev || this._isNavigating) return;
      this._jumpToken = (this._jumpToken || 0) + 1;
      this._isNavigating = true;
      const clamped = Math.max(0, Math.min(offset, Math.max(0, this.total - 1)));
      this.images = [];
      this.startOffset = clamped;
      this.offset = clamped;
      this.hasMore = true;
      this.loading = false;
      try {
        await this.loadMore({ force: true });
      } finally {
        this._isNavigating = false;
      }
      const container = document.getElementById('gallery-contents');
      if (container) container.scrollTop = 0;
      if (this.startOffset > 0 && container) {
        this.$nextTick(() => {
          if (container.scrollHeight <= container.clientHeight + 20) {
            this.loadPrevious();
          }
        });
      }
    },

    jumpBy(delta) {
      const current = this.startOffset > 0 ? this.startOffset : Math.max(0, this.offset - this.limit);
      const target = Math.max(0, Math.floor((current + delta) / this.limit) * this.limit);
      return this.jumpToOffset(target);
    },

    jumpToStart() { return this.jumpToOffset(0); },

    jumpToEnd() {
      const last = Math.max(0, Math.floor((this.total - 1) / this.limit) * this.limit);
      return this.jumpToOffset(last);
    },

    jumpToMid() {
      const mid = Math.max(0, Math.floor(this.total / 2 / this.limit) * this.limit);
      return this.jumpToOffset(mid);
    },

    async _fetchPage(offset, limit) {
      if (this.mode === 'compare') {
        if (!this.compareRef) return null;
        const params = new URLSearchParams({ reference: this.compareRef, offset, limit });
        for (const f of this.compareFields) params.append('fields', f);
        for (const k of this.compareModels) params.append('models', k);
        const resp = await fetch(`/api/v1/images/compare?${params}`);
        if (!resp.ok) throw new Error(resp.statusText);
        return await resp.json();
      }
      if (this.mode === 'search') {
        const q = this.globalSearchQuery.trim();
        if (!q) return null;
        const params = new URLSearchParams({
          q, offset, limit, sort_by: this.sortBy, sort_dir: this.sortDir,
        });
        if (this.starredFirst) params.set('starred_first', 'true');
        const resp = await fetch(`/api/v1/images/search?${params}`);
        if (!resp.ok) throw new Error(resp.statusText);
        return await resp.json();
      }
      if (!this.selectedBoardId) return null;
      const params = new URLSearchParams({
        board_id: this.selectedBoardId, offset, limit,
      });
      if (this.search) params.set('search', this.search);
      params.set('sort_by', this.sortBy);
      params.set('sort_dir', this.sortDir);
      if (this.starredFirst) params.set('starred_first', 'true');
      const resp = await fetch(`/api/v1/images/?${params}`);
      if (!resp.ok) throw new Error(resp.statusText);
      return await resp.json();
    },

    async loadPrevious() {
      if (this.loading || this.loadingPrev || this._isNavigating || this.startOffset <= 0) return;
      if (this.mode === 'history') return;
      const prevOffset = Math.max(0, this.startOffset - this.limit);
      const prevLimit = this.startOffset - prevOffset;
      if (prevLimit <= 0) return;

      const boardId = this.selectedBoardId;
      const mode = this.mode;
      const searchToken = this._globalSearchToken;
      const jumpToken = this._jumpToken;

      this.loadingPrev = true;
      try {
        const data = await this._fetchPage(prevOffset, prevLimit);
        if (!data) return;
        if (this.mode !== mode || this.selectedBoardId !== boardId
            || this._globalSearchToken !== searchToken || this._jumpToken !== jumpToken) {
          return;
        }
        const batch = data.items || [];
        this._cacheImageMeta(batch);
        this.total = data.total;
        const existing = new Set(this.images.map(i => i.image_name));
        const fresh = batch.filter(i => !existing.has(i.image_name));
        const container = document.getElementById('gallery-contents');
        const prevScrollHeight = container ? container.scrollHeight : 0;
        const prevScrollTop = container ? container.scrollTop : 0;

        this.startOffset = prevOffset;
        if (fresh.length > 0) {
          this._deferThumbObserve = true;
          this.images = [...fresh, ...this.images];
          if (this._lastClickIdx !== null) this._lastClickIdx += fresh.length;
          this.$nextTick(() => {
            if (container) {
              const deltaH = container.scrollHeight - prevScrollHeight;
              if (deltaH > 0) container.scrollTop = prevScrollTop + deltaH;
            }
            this._flushPendingThumbs();
          });
        }
      } catch (e) {
      } finally {
        this.loadingPrev = false;
      }
    },

    async loadMore({ force = false } = {}) {
      if (this.loading || !this.hasMore || (!force && this._isNavigating)) return;
      // Non-browse modes use their own data sources.
      if (this.mode === 'compare') { await this.loadComparePage(); return; }
      if (this.mode === 'search')  { await this.loadGlobalSearchPage(); return; }
      if (this.mode === 'history') { this._renderHistoryGrid(); return; }
      if (!this.selectedBoardId) return;
      this.loading = true;
      try {
        const data = await this._fetchPage(this.offset, this.limit);
        if (!data) return;
        const batch = data.items;
        this._cacheImageMeta(batch);
        this.total = data.total;
        this.images.push(...batch);
        this.offset += batch.length;
        this.hasMore = batch.length === this.limit;
      } catch (e) {
      } finally {
        this.loading = false;
      }
    },

    _insertImageInOrder(img) {
      const dir = this.sortDir === 'asc' ? 1 : -1;
      const key = this.sortBy === 'created_at' ? 'created_at' : 'request_serial_number';
      const getVal = (item) => {
        const v = item[key];
        if (v === null || v === undefined) return dir === 1 ? Infinity : -Infinity;
        return v;
      };

      const isStarredFirst = this.starredFirst;
      const compare = (a, b) => {
        if (isStarredFirst && a.starred !== b.starred) {
          return a.starred ? -1 : 1;
        }
        const va = getVal(a);
        const vb = getVal(b);
        return va < vb ? -dir : va > vb ? dir : 0;
      };

      const imgs = [...this.images];
      let lo = 0, hi = imgs.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (compare(imgs[mid], img) <= 0) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      imgs.splice(lo, 0, img);
      this.images = imgs;
    },

    async prependImage(imageName) {
      if (this.mode !== 'browse') return;  // compare/search results are query-driven
      if (this.images.some(i => i.image_name === imageName)) return;
      try {
        const resp = await fetch(`/api/v1/images/i/${imageName}/metadata`);
        if (resp.ok) {
          const meta = await resp.json();
          if (!this.images.some(i => i.image_name === meta.image_name)) {
            this._insertImageInOrder(meta);
            this.offset += 1;
            this.total += 1;
          }
        }
      } catch (e) { this.resetAndLoad(); }
    },

    _ensureThumbObserver() {
      if (this._thumbObserver) return this._thumbObserver;
      if (typeof IntersectionObserver === 'undefined') return null;
      const container = document.getElementById('gallery-contents');
      this._thumbObserver = new IntersectionObserver(entries => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const el = entry.target;
          if (el.dataset?.src && !el.getAttribute('src')) {
            el.src = el.dataset.src;
          }
          this._thumbObserver.unobserve(el);
        }
      }, { root: container || null, rootMargin: '50px' });
      return this._thumbObserver;
    },

    observeThumb(el) {
      if (!el || el.getAttribute('src')) return;
      if (this._deferThumbObserve) {
        this._pendingThumbs.push(el);
        return;
      }
      const obs = this._ensureThumbObserver();
      if (obs) {
        obs.observe(el);
      } else if (el.dataset?.src) {
        el.src = el.dataset.src;
      }
    },

    _flushPendingThumbs() {
      this._deferThumbObserve = false;
      const pending = this._pendingThumbs;
      this._pendingThumbs = [];
      for (const el of pending) this.observeThumb(el);
    },

    setupInfiniteScroll() {
      const container = document.getElementById('gallery-contents');
      const sentinel = document.getElementById('gallery-sentinel');
      if (sentinel) {
        new IntersectionObserver(entries => {
          if (entries[0].isIntersecting) this.loadMore();
        }, { root: container || null, rootMargin: '100px' }).observe(sentinel);
      }
      const topSentinel = document.getElementById('gallery-sentinel-top');
      if (topSentinel) {
        new IntersectionObserver(entries => {
          if (entries[0].isIntersecting && this.startOffset > 0) this.loadPrevious();
        }, { root: container || null, rootMargin: '100px' }).observe(topSentinel);
      }
      if (container) {
        container.addEventListener('scroll', () => {
          if (this.startOffset > 0 && container.scrollTop <= 100) {
            this.loadPrevious();
          }
        }, { passive: true });
        container.addEventListener('wheel', (e) => {
          if (this.startOffset > 0 && container.scrollTop <= 0 && e.deltaY < 0) {
            this.loadPrevious();
          }
        }, { passive: true });
      }
    },

    setupArrowNav() {
      document.addEventListener('keydown', (e) => {
        if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
        if (e.altKey || e.metaKey || e.ctrlKey) return;
        if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) return;
        e.preventDefault();

        if (this.images.length === 0) return;

        const idx = this.images.findIndex(i => i.image_name === this.selectedImageName);
        if (idx === -1) {
          this.selectImage(this.images[0].image_name, 0);
          return;
        }

        const isNext = e.key === 'ArrowRight' || e.key === 'ArrowDown';
        const delta  = e.key === 'ArrowDown' || e.key === 'ArrowUp' ? this.thumbsPerRow : 1;
        const newIdx = Math.max(0, Math.min(this.images.length - 1, idx + (isNext ? delta : -delta)));

        if (newIdx !== idx) {
          this.selectImage(this.images[newIdx].image_name, newIdx);
          document.querySelectorAll('.thumb-wrapper')[newIdx]?.scrollIntoView({ block: 'nearest' });
        }
        if (newIdx >= this.images.length - 10) this.loadMore();
        if (newIdx <= 10 && this.startOffset > 0) this.loadPrevious();
      });
    },

    // Plain single-select (also used by arrow nav)
    selectImage(imageName, idx = null) {
      this.selectedImageName = imageName;
      this.selectedImageNames = imageName ? [imageName] : [];
      if (idx !== null) this._lastClickIdx = idx;
      this.$dispatch('select-image', { imageName, fromGallery: true });
      this._scheduleLastViewedSave(imageName);
    },

    // Debounced PUT of the implicit last-viewed bookmark for one browse-mode
    // selection. Rapid arrow-key navigation replaces the timer, so a burst
    // produces a single request with the final image. Compare-mode selections
    // are not recorded (compare results span boards). Null is ignored, so the
    // "clear selection on board switch" flow can never wipe a restore point.
    _scheduleLastViewedSave(imageName) {
      if (!imageName || this.mode !== 'browse') return;
      if (this._lastViewedSaveTimer) clearTimeout(this._lastViewedSaveTimer);
      this._lastViewedSaveTimer = setTimeout(async () => {
        this._lastViewedSaveTimer = null;
        try {
          const resp = await fetch(
            `/api/v1/images/i/${encodeURIComponent(imageName)}/last-viewed`,
            { method: 'PUT' },
          );
          // The payload carries board_id + metadata the dropdown row needs.
          if (resp.ok) this.lastViewedImage = await resp.json();
        } catch (_) { /* swallow — the next selection retries */ }
      }, 400);
    },

    // Click handler for thumbnails — handles plain / shift / cmd(ctrl)
    handleThumbClick(e, imageName, idx) {
      if (e.shiftKey && this._lastClickIdx !== null) {
        // Extend selection range from anchor to current
        const lo = Math.min(this._lastClickIdx, idx);
        const hi = Math.max(this._lastClickIdx, idx);
        this.selectedImageNames = this.images.slice(lo, hi + 1).map(i => i.image_name);
      } else if (e.metaKey || e.ctrlKey) {
        // Toggle individual image
        const pos = this.selectedImageNames.indexOf(imageName);
        if (pos === -1) {
          this.selectedImageNames = [...this.selectedImageNames, imageName];
        } else {
          this.selectedImageNames = this.selectedImageNames.filter(n => n !== imageName);
        }
        this._lastClickIdx = idx;
      } else {
        // Plain click — single select + update main display
        this.selectImage(imageName, idx);
      }
    },

    handleExternalSelect(event) {
      const name = event.detail.imageName;
      this.selectedImageName = name;
      if (name) {
        this.selectedImageNames = [name];
        const idx = this.images.findIndex(i => i.image_name === name);
        if (idx !== -1) this._lastClickIdx = idx;
      } else {
        this.selectedImageNames = [];
      }
      // Queue viewer / info overlay selections record against the image's own
      // board (derived server-side), not whichever board is open here.
      this._scheduleLastViewedSave(name);
    },

    // ── Hover actions ────────────────────────────────────────────────────

    async starImage(imageName, starred) {
      const img = this.images.find(i => i.image_name === imageName);
      if (img) img.starred = starred;
      try {
        const resp = await fetch(`/api/v1/images/i/${imageName}/star?starred=${starred}`, { method: 'PATCH' });
        if (resp.ok) {
          const updated = await resp.json();
          if (img) img.starred = updated.starred;
          this.$dispatch('image-star-updated', { imageName, starred: updated.starred });
        }
      } catch (e) {
        if (img) img.starred = !starred;
      }
    },

    // ── Bookmarks ────────────────────────────────────────────────────────

    // One optimistic PATCH; reverts silently on network failure (matches
    // starImage). Callers refresh the dropdown state via _loadBookmarks().
    async _patchBookmark(imageName, bookmarked) {
      const img = this.images.find(i => i.image_name === imageName);
      if (img) img.bookmarked = bookmarked;
      try {
        const resp = await fetch(
          `/api/v1/images/i/${encodeURIComponent(imageName)}/bookmark?bookmarked=${bookmarked}`,
          { method: 'PATCH' },
        );
        if (resp.ok && img) img.bookmarked = (await resp.json()).bookmarked;
      } catch (e) {
        if (img) img.bookmarked = !bookmarked;
      }
    },

    async toggleBookmark(imageName, bookmarked) {
      await this._patchBookmark(imageName, bookmarked);
      await this._loadBookmarks();
    },

    // Rows for the header dropdown: the pinned "Last viewed" row first, then
    // every explicit bookmark except a duplicate of the last-viewed image.
    // (The server intentionally returns the image in both places.)
    bookmarkRows() {
      const rows = [];
      const last = this.lastViewedImage;
      if (last) rows.push({ ...last, isLast: true });
      for (const b of this.bookmarkItems) {
        if (!last || b.image_name !== last.image_name) rows.push(b);
      }
      return rows;
    },

    // True when at least one image is selected and all selections are
    // bookmarked — drives the context-menu label and the bulk decision.
    selectedAllBookmarked() {
      if (!this.selectedImageNames.length) return false;
      return this.selectedImageNames.every(
        name => this.images.find(i => i.image_name === name)?.bookmarked);
    },

    // Bulk toggle from the context menu: unbookmark all when every selected
    // image is bookmarked, otherwise bookmark all. Sequential PATCHes like
    // deleteSelected, one bookmark reload at the end.
    async toggleBookmarkSelected() {
      const names = [...this.selectedImageNames];
      if (!names.length) return;
      this.ctxMenu.open = false;
      const value = !this.selectedAllBookmarked();
      for (const name of names) await this._patchBookmark(name, value);
      await this._loadBookmarks();
    },

    jumpToBookmark(imageName) {
      this.jumpToImage(imageName, { boardId: this.selectedBoardId });
    },

    // Secondary text for a bookmark dropdown row: "#<serial> · <YYYY-MM-DD>",
    // with em-dash placeholders (never raw ISO strings).
    bookmarkMeta(image) {
      const serial = image?.request_serial_number ?? null;
      const date = (image?.created_at || '').slice(0, 10);
      return `#${serial ?? '—'} · ${date || '—'}`;
    },

    async deleteImage(imageName) {
      if (!confirm('Delete this image?')) return;
      try {
        const resp = await fetch(`/api/v1/images/i/${imageName}`, { method: 'DELETE' });
        if (!resp.ok) return;
        const res = await resp.json().catch(() => null);
        if (res && res.board_id && 'latest_image' in res) {
          this._updateGalleryHero(res.board_id, res.latest_image);
        }
        this.images = this.images.filter(i => i.image_name !== imageName);
        this.offset = Math.max(0, this.offset - 1);
        this.total  = Math.max(0, this.total  - 1);
        this.selectedImageNames = this.selectedImageNames.filter(n => n !== imageName);
        if (this.selectedImageName === imageName) {
          this.selectedImageName = null;
          this.$dispatch('select-image', { imageName: null, fromGallery: true });
        }
      } catch (e) {}
    },

    // ── Bulk operations ──────────────────────────────────────────────────

    async deleteSelected() {
      const names = [...this.selectedImageNames];
      if (!names.length) return;
      if (!confirm(`Delete ${names.length} image${names.length !== 1 ? 's' : ''}?`)) return;
      this.ctxMenu.open = false;
      let removedMain = false;
      for (const name of names) {
        try {
          const resp = await fetch(`/api/v1/images/i/${name}`, { method: 'DELETE' });
          if (resp.ok) {
            const res = await resp.json().catch(() => null);
            if (res && res.board_id && 'latest_image' in res) {
              this._updateGalleryHero(res.board_id, res.latest_image);
            }
            this.images = this.images.filter(i => i.image_name !== name);
            this.offset = Math.max(0, this.offset - 1);
            this.total  = Math.max(0, this.total  - 1);
            if (this.selectedImageName === name) removedMain = true;
          }
        } catch (e) {}
      }
      this.selectedImageNames = [];
      if (removedMain) {
        this.selectedImageName = null;
        this.$dispatch('select-image', { imageName: null, fromGallery: true });
      }
    },

    // ── Context menu ─────────────────────────────────────────────────────

    openContextMenu(e, imageName, idx) {
      e.preventDefault();
      e.stopPropagation();
      // If right-clicked image isn't already selected, make it the selection
      if (!this.selectedImageNames.includes(imageName)) {
        this.selectedImageNames = [imageName];
        this._lastClickIdx = idx;
      }
      this.ctxMenu = { open: true, x: e.clientX, y: e.clientY };
    },

    // ── Move modal ───────────────────────────────────────────────────────

    openMoveModal() {
      this.ctxMenu.open = false;
      // Pre-select the last destination the user moved to, if it still exists
      // and isn't the board currently being viewed (which isn't a destination).
      const remembered = this._moveTargetBoardId;
      const valid = remembered
        && remembered !== this.selectedBoardId
        && this.galleries.some(g => g.board_id === remembered);
      this.moveModal = { open: true, targetBoardId: valid ? remembered : null };
    },

    closeMoveModal() {
      this.moveModal.open = false;
    },

    async confirmMove() {
      const { targetBoardId } = this.moveModal;
      if (!targetBoardId) return;
      const names = [...this.selectedImageNames];
      const movedSet = new Set(names);
      const selectedWasMoved = movedSet.has(this.selectedImageName);
      const selectedIdx = this.images.findIndex(i => i.image_name === this.selectedImageName);
      this._moving = true;
      this.moveModal.open = false;
      try {
        const resp = await fetch('/api/v1/images/move', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            image_names: names,
            source_board_id: this.selectedBoardId,
            target_board_id: targetBoardId,
          }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        const res = await resp.json().catch(() => null);
        if (res) {
          if ('source_latest_image' in res) this._updateGalleryHero(this.selectedBoardId, res.source_latest_image);
          if ('target_latest_image' in res) this._updateGalleryHero(targetBoardId, res.target_latest_image);
        }
        this.images = this.images.filter(i => !movedSet.has(i.image_name));
        this.offset = Math.max(0, this.offset - names.length);
        this.total  = Math.max(0, this.total  - names.length);
        if (selectedWasMoved) {
          this.selectedImageNames = [];
          this._lastClickIdx = null;
          if (this.images.length === 0) {
            this.selectedImageName = null;
            this.$dispatch('select-image', { imageName: null, fromGallery: true });
          } else {
            const nextIdx = Math.min(selectedIdx, this.images.length - 1);
            this.selectImage(this.images[nextIdx].image_name, nextIdx);
          }
        } else {
          this.selectedImageNames = [];
          this._lastClickIdx = null;
          const curIdx = this.images.findIndex(i => i.image_name === this.selectedImageName);
          if (curIdx !== -1) this._lastClickIdx = curIdx;
        }
        this._moveTargetBoardId = targetBoardId;   // remember for next time
      } catch (err) {
        alert(`Move failed: ${err.message}`);
      } finally {
        this._moving = false;
      }
    },

    // ── Regenerate modal ──────────────────────────────────────────────

    openRegenerateModal() {
      this.ctxMenu.open = false;
      this.regenModal = { open: true, selectedModelKey: null, priority: false, _enqueuing: false, _progress: null };
      window.dispatchEvent(new CustomEvent('request-models-list'));
    },

    closeRegenerateModal() {
      if (this.regenModal._enqueuing) return;
      this.regenModal.open = false;
    },

    async confirmRegenerate() {
      const names = [...this.selectedImageNames];
      const modelKey = this.regenModal.selectedModelKey;
      // The modal checkbox is the ⏫ prepend option: rank 2 (min) so these
      // queue ahead of plain rank-1 work. Ordering uses batch.priority only.
      const priority = this.regenModal.priority ? 2 : 1;
      if (!names.length || !modelKey) return;

      this.regenModal._enqueuing = true;
      this.regenModal._progress = { done: 0, total: names.length };

      const targetModel = (this.availableModels || []).find(m => m.key === modelKey);
      const lockedCfg = typeof cfgLockForModel === 'function' ? cfgLockForModel(targetModel) : null;

      try {
        for (const name of names.toReversed()) {
          const metaResp = await fetch(`/api/v1/images/i/${name}/metadata`);
          if (!metaResp.ok) continue;
          const meta = await metaResp.json();

          const batch = {
            prompt: meta.prompt,
            negative_prompt: meta.negative_prompt || "",
            seed: meta.seed,
            width: meta.width,
            height: meta.height,
            steps: meta.steps,
            cfg: lockedCfg !== null ? lockedCfg : meta.cfg,
            cfg_rescale_multiplier: meta.cfg_rescale_multiplier || 0.0,
            sampler: meta.sampler,
            prediction_type: meta.prediction_type || "default",
            // Reproduce the original CFG-null choice (diffusers-ui-gs7).
            null_conditioning: meta.null_conditioning || "trained",
            // Reproduce the original NAG state (diffusers-ui-cx3): a recorded
            // nag_scale means NAG drove the render; its absence means it did
            // not — resend 1.0 (off) so a NAG-capable model doesn't start
            // guidance on its own for this regeneration.
            nag_scale: meta.nag_scale != null ? meta.nag_scale : 1.0,
            nag_tau: meta.nag_tau != null ? meta.nag_tau : 2.5,
            nag_alpha: meta.nag_alpha != null ? meta.nag_alpha : 0.25,
            model_key: modelKey,
            board_id: this.selectedBoardId,
            count: 1,
            priority: priority,
          };
          if (meta.source_image) {
            batch.init_image = meta.source_image;
            batch.strength = meta.strength;
            batch.source_width = meta.source_width;
            batch.source_height = meta.source_height;
            batch.crop_left = meta.crop_left || 0.0;
            batch.crop_top = meta.crop_top || 0.0;
            batch.crop_width = meta.crop_width || 0.0;
            batch.crop_height = meta.crop_height || 0.0;
          }

          await fetch('/api/v1/queue/default/enqueue_batch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ batch }),
          });

          this.regenModal._progress.done++;
        }
        this.selectedImageNames = [];
        this.regenModal.open = false;
      } catch (e) {
        alert(`Regenerate failed: ${e.message}`);
      } finally {
        this.regenModal._enqueuing = false;
        this.regenModal._progress = null;
      }
    },

    // ── Video thumbnail helpers (diffusers-ui-dok.3) ─────────────────────

    isVideoItem(img) {
      if (!img) return false;
      return img.media_type === 'video' || (img.image_name || '').toLowerCase().endsWith('.mp4');
    },

    videoBadgeText(img) {
      if (!this.isVideoItem(img)) return '';
      const dur = typeof formatVideoDuration === 'function'
        ? formatVideoDuration(img.num_frames, img.fps)
        : '';
      return dur ? `▶ ${dur}` : '▶';
    },

    onThumbMouseEnter(img) {
      if (this.isVideoItem(img)) {
        this.hoveredVideoName = img.image_name;
      }
    },

    onThumbMouseLeave(img, el) {
      if (el) {
        const vid = el.querySelector('video.thumb-hover-video');
        if (vid) {
          try {
            vid.pause();
            vid.currentTime = 0;
            vid.removeAttribute('src');
            vid.load();
          } catch (_) {}
        }
      }
      if (!img || this.hoveredVideoName === img.image_name) {
        this.hoveredVideoName = null;
      }
    },

    selectedFirstIsVideo() {
      const name = this.selectedImageNames[0];
      if (!name) return false;
      if (name.toLowerCase().endsWith('.mp4')) return true;
      const found = this.images.find(i => i.image_name === name);
      return this.isVideoItem(found);
    },

    // ── Img2img source ───────────────────────────────────────────────────

    async useAsImg2imgSource() {
      const name = this.selectedImageNames[0];
      if (!name || this.selectedFirstIsVideo()) return;
      this.ctxMenu.open = false;
      try {
        const resp = await fetch(`/api/v1/images/i/${name}/metadata`);
        if (!resp.ok) return;
        const meta = await resp.json();
        if (meta.media_type === 'video') return;
        window.dispatchEvent(new CustomEvent('set-source-image', {
          detail: {
            name,
            url: `/api/v1/images/i/${name}/full`,
            width: meta.width,
            height: meta.height,
          },
        }));
      } catch (_) {}
    },

    // Multi-reference (diffusers-ui-2xi.5): append the selected image to the
    // Generate panel's reference tray instead of replacing the primary source —
    // app() listens for 'add-reference-image' and de-dupes.
    async addAsReferenceImage() {
      const name = this.selectedImageNames[0];
      if (!name || this.selectedFirstIsVideo()) return;
      this.ctxMenu.open = false;
      try {
        const resp = await fetch(`/api/v1/images/i/${name}/metadata`);
        if (!resp.ok) return;
        const meta = await resp.json();
        if (meta.media_type === 'video') return;
        window.dispatchEvent(new CustomEvent('add-reference-image', {
          detail: {
            name,
            url: `/api/v1/images/i/${name}/full`,
            width: meta.width,
            height: meta.height,
          },
        }));
      } catch (_) {}
    },

    // ── Drag-and-drop reordering ─────────────────────────────────────────

    onDragStart(idx, e) {
      this._dragSrcIdx = idx;
      e.dataTransfer.effectAllowed = 'move';
    },

    onDragOver(idx, e) {
      e.preventDefault();
      e.dataTransfer.dropEffect = 'move';
    },

    onDrop(idx) {
      if (this._dragSrcIdx === null || this._dragSrcIdx === idx) {
        this._dragSrcIdx = null;
        return;
      }
      const imgs = [...this.images];
      const [moved] = imgs.splice(this._dragSrcIdx, 1);
      imgs.splice(idx, 0, moved);
      this.images = imgs;
      this._dragSrcIdx = null;
    },

    onDragEnd() { this._dragSrcIdx = null; },

    _updateGalleryHero(boardId, latestImage) {
      const g = this.galleries.find(x => x.board_id === boardId);
      if (!g) return;
      g.latest_image = latestImage ?? null;
      g.latest_image_name = latestImage ?? null;
      this._notifyGalleriesUpdated();
    },

    // ── WebSocket event handler ──────────────────────────────────────────

    _handleWsEvent(msg) {
      const { event, data } = msg;      if (event === 'board_created') {
        if (!this.galleries.some(g => g.board_id === data.board_id)) {
          data.image_count = data.image_count ?? 0;
          data.latest_image = data.latest_image ?? null;
          data.latest_image_name = data.latest_image_name ?? data.latest_image ?? null;
          this.galleries.push(data);
          this._notifyGalleriesUpdated();
        }
      } else if (event === 'board_renamed') {
        const g = this.galleries.find(g => g.board_id === data.board_id);
        if (g) { g.board_name = data.board_name; this._notifyGalleriesUpdated(); }
      } else if (event === 'board_deleted') {
        this.galleries = this.galleries.filter(g => g.board_id !== data.board_id);
        this._notifyGalleriesUpdated();
        if (this.selectedBoardId === data.board_id) {
          this.selectedBoardId = this.galleries[0]?.board_id ?? null;
          this.$dispatch('select-image', { imageName: null });
          this.selectedImageName = null;
          this._clearSelection();
          this.openGallery(this.selectedBoardId);
        }
      } else if (event === 'image_created') {
        const g = this.galleries.find(x => x.board_id === data.board_id);
        if (g) {
          g.image_count = (g.image_count || 0) + 1;
          g.latest_image = data.image_name;
          g.latest_image_name = data.image_name;
        }
        this._notifyGalleriesUpdated();
        if (this.mode === 'compare') {
          // The new image may not match the current identity hash — re-query
          // (debounced) instead of inserting (§2.8).
          this._debouncedCompareReload();
        } else if (this.mode === 'browse' && data.board_id === this.selectedBoardId &&
            !this.images.some(i => i.image_name === data.image_name)) {
          if (this.startOffset > 0 && this.sortDir === 'desc') {
            this.startOffset += 1;
            this.offset += 1;
            this.total += 1;
          } else {
            this._insertImageInOrder(data);
            this.offset += 1;
            this.total += 1;
          }
        }
      } else if (event === 'image_deleted') {
        // Keep bookmark state consistent even if the image isn't on the grid
        // (a delete in another tab / from the queue viewer).
        this.bookmarkItems = this.bookmarkItems.filter(b => b.image_name !== data.image_name);
        if (this.lastViewedImage?.image_name === data.image_name) this.lastViewedImage = null;
        const gDel = this.galleries.find(x => x.board_id === data.board_id);
        if (gDel) {
          gDel.image_count = Math.max(0, (gDel.image_count || 0) - 1);
          if ('latest_image' in data) {
            gDel.latest_image = data.latest_image ?? null;
            gDel.latest_image_name = data.latest_image ?? null;
          } else if (gDel.latest_image === data.image_name || gDel.latest_image_name === data.image_name) {
            gDel.latest_image = null;
            gDel.latest_image_name = null;
          }
          this._notifyGalleriesUpdated();
        }
        if (this.images.some(i => i.image_name === data.image_name)) {
          this.images = this.images.filter(i => i.image_name !== data.image_name);
          this.offset = Math.max(0, this.offset - 1);
          this.total = Math.max(0, this.total - 1);
          this.selectedImageNames = this.selectedImageNames.filter(n => n !== data.image_name);
          if (this.selectedImageName === data.image_name) {
            this.selectedImageName = null;
            this.$dispatch('select-image', { imageName: null, fromGallery: true });
          }
        }
      } else if (event === 'images_moved') {
        // Bookmarks travel with the image rows — re-fetch the board's rows
        // whenever the current board is either side of the move.
        if (data.source_board_id === this.selectedBoardId ||
            data.target_board_id === this.selectedBoardId) {
          this._loadBookmarks();
        }
        const srcG = this.galleries.find(x => x.board_id === data.source_board_id);
        if (srcG) {
          const moved = (data.image_names || []).length;
          srcG.image_count = Math.max(0, (srcG.image_count || 0) - moved);
          if ('source_latest_image' in data) {
            srcG.latest_image = data.source_latest_image ?? null;
            srcG.latest_image_name = data.source_latest_image ?? null;
          } else if ((data.image_names || []).includes(srcG.latest_image) || (data.image_names || []).includes(srcG.latest_image_name)) {
            srcG.latest_image = null;
            srcG.latest_image_name = null;
          }
        }
        const tgtG = this.galleries.find(x => x.board_id === data.target_board_id);
        if (tgtG) {
          const moved = (data.image_names || []).length;
          tgtG.image_count = (tgtG.image_count || 0) + moved;
          if ('target_latest_image' in data) {
            tgtG.latest_image = data.target_latest_image ?? null;
            tgtG.latest_image_name = data.target_latest_image ?? null;
          } else if (!tgtG.latest_image && moved > 0) {
            tgtG.latest_image = data.image_names[0];
            tgtG.latest_image_name = data.image_names[0];
          }
        }
        this._notifyGalleriesUpdated();
        // Another tab moved images out of (or into) this gallery
        if (data.source_board_id === this.selectedBoardId) {
          const movedSet = new Set(data.image_names);
          const removedCount = this.images.filter(i => movedSet.has(i.image_name)).length;
          const selectedWasMoved = movedSet.has(this.selectedImageName);
          const selectedIdx = this.images.findIndex(i => i.image_name === this.selectedImageName);
          this.images = this.images.filter(i => !movedSet.has(i.image_name));
          this.offset = Math.max(0, this.offset - removedCount);
          this.total  = Math.max(0, this.total  - removedCount);
          this.selectedImageNames = this.selectedImageNames.filter(n => !movedSet.has(n));
          if (selectedWasMoved) {
            this._lastClickIdx = null;
            if (this.images.length === 0) {
              this.selectedImageName = null;
              this.$dispatch('select-image', { imageName: null, fromGallery: true });
            } else {
              const nextIdx = Math.min(selectedIdx, this.images.length - 1);
              this.selectImage(this.images[nextIdx].image_name, nextIdx);
            }
          } else {
            const curIdx = this.images.findIndex(i => i.image_name === this.selectedImageName);
            this._lastClickIdx = curIdx !== -1 ? curIdx : null;
          }
        }
      } else if (event === 'sync_completed') {
        this.loadGalleries();
      } else if (event === 'workspace_switched') {
        this.mode = 'browse';
        this.search = '';
        this.selectedImageName = null;
        this.selectedImageNames = [];
        this.images = [];
        this.selectedBoardId = data?.default_board_id || null;
        this.$dispatch('select-image', { imageName: null, fromGallery: true });
        this.loadGalleries();
      }
    },

    async createGallery() {
      const name = prompt('Gallery name:', 'New Gallery');
      if (!name) return;
      try {
        const resp = await fetch(`/api/v1/boards/?board_name=${encodeURIComponent(name)}`, { method: 'POST' });
        if (resp.ok) {
          const g = await resp.json();
          this.galleries.push(g);
          this._notifyGalleriesUpdated();
          this.selectedBoardId = g.board_id;
          this.openGallery(g.board_id);
        }
      } catch (e) {}
    },
  };
}

// Register with Alpine so x-data="gallery" resolves reliably before DOM scan.
document.addEventListener('alpine:init', () => {
  Alpine.data('gallery', gallery);
});

window.gallery = gallery;

