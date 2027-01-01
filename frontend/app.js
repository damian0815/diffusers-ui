/* frontend/app.js — Control panel Alpine.js component */

const UI_STATE_KEY = 'diffusers-ui:app-state';
const VIEW_HISTORY_KEY = 'diffusers-ui:view-history';
const UI_STATE_SCALARS = [
  'prompt', 'negativePrompt', 'seed', 'width', 'height', 'steps', 'cfg',
  'cfgRescale', 'sampler', 'predictionType', 'batchCount', 'priority',
  'nullConditioning', 'nagScale', 'numFrames', 'fps', 'autoSelectLatest',
  'showPreview', 'showInfoOverlay', 'lockAspectRatio', 'selectedAspectRatio',
  'sourceStrength', 'activeTab', 'localScanPath', 'modelKey', 'targetBoardId',
  'composeScanDir',
];

// Sampler display names for the Generate-panel select (single source).
const SAMPLER_LABELS = {
  dpmpp: 'DPM++', dpmpp_sde: 'DPM++ SDE', dpmpp_2m: 'DPM++ 2M',
  dpmpp_2m_sde: 'DPM++ 2M SDE', dpmpp_3m: 'DPM++ 3M', euler: 'Euler',
  euler_a: 'Euler A', euler_flowmatch_dynshift: 'Euler FM DynShift',
  euler_flowmatch_shift1: 'Euler FM Shift1', euler_flowmatch_shift8: 'Euler FM Shift8',
  ddim: 'DDIM', lms: 'LMS', kdpm_2_a: 'KDPM2 A',
};
// Which samplers a given base can run is NOT decided here: BaseSpec declares it
// once in backend/model_registry/bases.py and bases.js exposes it as
// samplersForBase()/defaultSamplerForBase() (hydrated from
// GET /api/v2/models/bases). SAMPLER_LABELS stays the single source for
// display names only.

// Fresh Add-Composed section form (the scan dir is a separate persisted
// scalar, composeScanDir).
function blankComposeForm() {
  return {
    name: '', baseKey: '', transformerPath: '', error: '', pending: false,
    scanFiles: [], scanDone: false, scanPending: false,
  };
}

function app() {
  return {
    // ---- Form state ----
    prompt: '',
    negativePrompt: '',
    seed: -1,
    width: 512,
    height: 512,
    steps: 20,
    cfg: 7.5,
    cfgRescale: 0.0,
    sampler: 'dpmpp_2m',
    predictionType: 'default',
    modelKey: '',
    batchCount: 1,
    // SANA CFG-null choice (diffusers-ui-gs7): 'trained' = the model's
    // y_embedding null, 'empty' = the encoded "". Sent with every enqueue; only
    // bases whose capability row says trainedNull use it.
    nullConditioning: 'trained',
    // NAG strength (diffusers-ui-cx3): the user-facing knob. tau/alpha are fixed
    // defaults for v1 (not shown) but sent so the request is explicit. nagScale
    // 1.0 = off. Only bases whose capability row says nag use these.
    nagScale: 3.0,
    nagTau: 2.5,
    nagAlpha: 0.25,
    // Video generation parameters (diffusers-ui-dok.2): sent only when the
    // active base declares capabilities.mediaType === 'video'.
    numFrames: 49,
    fps: 24,
    priority: 1,                // queue rank sent by Generate / ⌘↩ (min 1; ⌘⇧↩ adds 1)
    targetBoardId: null,
    _galleries: [],

    // ---- UI state ----
    activeTab: 'generate',
    models: [],
    // GET /api/v2/models/sana-null-embed snapshot (Models tab, diffusers-ui-0p6):
    // {items: [{model_key, name, loaded, probe, job}], sidecars: [...], dir}.
    nullEmbeds: { items: [], sidecars: [], dir: '' },
    nullEmbedCopyFrom: {},    // model key → sidecar stem chosen in the row
    _nullEmbedTimer: null,
    // BaseSpec rows hydrated from GET /api/v2/models/bases (bases.js).
    availableBases: getBaseSpecs(),
    selectedImageName: null,
    selectedImageMeta: null,
    _viewHistory: [],           // ordered list of viewed image_names (back/forward nav)
    _viewHistoryIdx: -1,        // index of current image in _viewHistory
    displaySrc: null,
    imageLoading: false,
    previewProgress: 0,
    renderStatus: null,        // live prep/upload/download/load status from WS render_status
    isGenerating: false,       // true while at least one job is in-flight
    isPaused: false,           // true when worker is paused (won't start new batches)
    maxBatchSize: 0,           // user-set cap on batch size (0 = auto)
    probeBatchSize: 0,         // current probe value from the memory advisor
    vaeSlicing: false,         // queue-level VAE slicing flag (OOM fallback)
    vaeSlicingPending: false,  // true while the VAE slicing toggle is saving
    editingBatchSize: false,   // true while the inline batch-size input is shown
    editBatchVal: 0,           // working value during editing
    vramUsed: 0,               // current device memory allocated (bytes)
    vramTotal: 0,              // total device memory (bytes)
    imagesPerSec: 0,           // rolling-window avg images/sec over last 20 gens
    runtimeMode: 'local',      // 'local' | 'remote'
    thinClient: false,         // true when running without local GPU/TI/BSF
    poolStatus: {
      all_unavailable: false,
      retry_in_s: 0,
      enabled_count: 0,
      total_count: 0,
      active_backend_id: null,
      backends: [],
    },
    poolRetryCountdown: 0,
    _poolCountdownTimer: null,
    newBackend: { name: '', url: 'http://127.0.0.1:8766', token: '', enabled: true },
    aliasEditKey: null,
    aliasEditForm: { aliasesText: '', hfId: '', remoteSources: {}, pending: false, error: '' },
    isEnqueuing: false,        // true during the enqueue network request
    _previewDataUrl: null,     // latest live-preview data URL (null = no current frame)
    _currentDisplayName: null, // image_name currently shown (null when showing preview/nothing)
    _galleryFirstImage: null,  // first image_name in the current gallery (null = empty gallery)
    _currentBoardId: null,     // board_id of the currently-selected gallery (set by board-changed event)
    queueItems: [],
    queueDetails: [],
    queueSummary: {},            // unfiltered per-status counts from the API
    queueModels: [],             // unfiltered distinct models (drives the model <select>)
    queueTotal: 0,               // filtered count of the current query
    queuePriorityCount: 0,       // filtered count of high-rank (priority_value > 1) items
    queueHasMore: false,
    _queuePage: 0,
    _queueLoading: false,
    _queueFilters: { state: 'all', status: [], model: '', q: '' },
    queueSearchDraft: '',
    _queueTimer: null,
    _queueUpdatedTimer: null,  // debounce for queue_updated (WS) reloads
    _queueChain: null,         // promise serialising queue-list fetches
    _queueUpdatedTimer: null,  // debounce for queue_updated (WS) reloads
    clearPending: false,       // action-feedback flags: true while the request is in flight
    prunePending: false,
    pausePending: false,
    cancelRequested: false,    // true after Cancel pressed, until the WS cancellation events arrive
    itemBusy: {},              // { "action:item_id": true } per-row action feedback
    errorMessage: null,
    _errorExpanded: false,     // true when the nav-error toast is expanded to show the full message
    _errorTimer: null,         // setTimeout handle for auto-hiding the toast
    errorLog: [],              // history of all errors: [{message, timeStr}]
    localScanPath: '',
    candidates: [],
    scanDone: false,
    discoverOpen: false,          // ── Discover models expandable section
    // ---- Add Composed expandable section (diffusers-ui-dox) ----
    composeOpen: false,
    composeScanDir: '',           // persisted search dir for trained transformers
    composeForm: blankComposeForm(),
    // ---- HF direct-install form ----
    hfInstall: {
      repoId: '',    // raw input — may be a full URL or bare repo id
      name: '',
      base: 'sd-1',
      apiKey: '',
      quantization: '',
      vaeTiling: false,
      useCompel: true,
      cfgLocked: false,
      _cfgLockedManual: false,
      pending: false,
    },
    modelEditingKey: null,
    modelEditName: '',
    vaeTilingPendingKey: null,
    useCompelPendingKey: null,
    cfgLockedPendingKey: null,
    autoSelectLatest: true,
    hfOpen: false,        // ── Add from HuggingFace expandable panel
    mergeOpen: false,     // ── Add Merge expandable panel (inline since diffusers-ui-dox)
    mergeForm: { name: '', error: '', pending: false, components: [] },
    // components: [{ key, name, selected: false, weight: 1.0, warning: null }, ...]

    // ---- Img2img state ----
    sourceImage: null,          // null | {name, url, width, height}
    sourceStrength: 0.75,
    // Extra reference images for multi-reference edits (diffusers-ui-2xi.5):
    // [{name, url, width, height}, …] ordered after the primary. Meaningful
    // only on reference_edit bases (FLUX.2 Klein) — kept across model switches
    // (the backend 422s them elsewhere), cleared with the source image.
    extraReferences: [],

    // ---- LoRA state ----
    loraEntries: [],            // all registered LoRAs from GET /api/v1/loras/
    activeLoras: [],            // [{key: "<uuid>", strength: 1.0}, ...]
    _loraQuery: '',             // editable picker text (typed, or picked from suggestions)
    loraEditingKey: null,
    loraEditName: '',

    // ---- Textual Inversion state ----
    embeddings: [],
    tiAutocomplete: {
      visible: false,
      matches: [],       // filtered EmbeddingEntry list
      index: 0,          // keyboard selection index
      top: 0,            // popup Y offset (px from textarea top)
      left: 0,           // popup X offset
      triggerStart: -1,  // char offset of the '<' that opened the popup
    },

    // ---- Preview & aspect-ratio state ----
    showPreview: true,
    showInfoOverlay: false,
    lockAspectRatio: false,
    selectedAspectRatio: '1:1',
    _aspectRatioValue: 1,
    _editingDim: null,
    _dimBeforeFocus: null,

    // Known aspect ratios for fuzzy matching
    _KNOWN_AR: [
      { v: '1:1',  rw: 1,  rh: 1  },
      { v: '5:4',  rw: 5,  rh: 4  },
      { v: '4:3',  rw: 4,  rh: 3  },
      { v: '3:2',  rw: 3,  rh: 2  },
      { v: '16:9', rw: 16, rh: 9  },
      { v: '4:5',  rw: 4,  rh: 5  },
      { v: '3:4',  rw: 3,  rh: 4  },
      { v: '2:3',  rw: 2,  rh: 3  },
      { v: '9:16', rw: 9,  rh: 16 },
    ],

    // idk
    loadedModelKey: null,
    clearingCache: false,
    resolutionStep: 8,
    cropRect: null,          // { left, top, width, height } in source pixels; null = no crop
    _showCropModal: false,

    async init() {
      // Register these listeners before any awaits so we never miss the events
      // the gallery fires during its own init (its /api/v1/boards/ fetch resolves
      // faster than the model/loras/embeddings calls below).
      window.addEventListener('board-changed', (e) => {
        this._currentBoardId = e.detail.boardId;
      });
      window.addEventListener('galleries-updated', (e) => {
        this._galleries = e.detail.galleries || [];
        this._validateTargetBoard();
      });

      this._restoreUiState();
      Layout.init();
      await this.loadBases();
      await this.loadModels();
      await this.fetchLoras();
      await this.loadEmbeddings();
      this._validateRestoredUiState();
      this.setupKeyboardShortcuts();
      this.loadWorkerStatus();
      this.loadRenderBackends();
      window.addEventListener('request-models-list', () => this.loadEmbeddings());

      // Initialise session-scoped state that can't be serialised as plain data
      this._finishedItemIds = new Set();

      // Auto-refresh queue details when on the queue tab
      this._handleTabChange(this.activeTab);
      this.$watch('activeTab', (tab) => this._handleTabChange(tab));

      for (const f of UI_STATE_SCALARS) {
        this.$watch(f, () => this._persistUiState());
      }
      this.$watch('activeLoras', () => this._persistUiState());
      this.$watch('sourceImage', () => this._persistUiState());
      this.$watch('extraReferences', () => this._persistUiState(), { deep: true });
      this.$watch('cropRect', () => this._persistUiState());
      this.$watch('hfInstall.repoId', () => this._persistUiState());
      this.$watch('hfInstall.name', () => this._persistUiState());
      this.$watch('hfInstall.base', () => this._persistUiState());
      this.$watch('hfInstall.quantization', () => this._persistUiState());
      window.addEventListener('pagehide', () => {
        this._persistUiState(true);
        this._persistViewHistory(true);
      });
      window.addEventListener('clear-view-history', () => this.clearViewHistory());

      // Keep the browser tab title in sync with pending job count.
      this.$watch('queueItems', (items) => {
        document.title = items.length > 0 ? `(${items.length}) diffusers-ui` : 'diffusers-ui';
      });

      connectPreview(({ item_id, image_b64, step, total_steps }) => {
        // If we haven't started tracking this item yet (e.g. the tab opened after
        // the job was enqueued, or the WS enqueue event was missed), start tracking now.
        if (item_id !== undefined && !this.queueItems.includes(item_id)) {
          this.queueItems = [...this.queueItems, item_id];
          this.isGenerating = true;
          this._pollItem(item_id); // safety-net timeout only
        }
        if (this.isGenerating) {
          this.previewProgress = total_steps > 0 ? step / total_steps : 0;
        }
        // Update live-preview display directly (bypass _refreshDisplay for performance)
        if (this.showPreview) {
          this._previewDataUrl = `data:image/jpeg;base64,${image_b64}`;
          this.displaySrc = this._previewDataUrl;
          this._currentDisplayName = null; // we are NOT showing a gallery image right now
        }
      });

      // Sync starred state when gallery updates it via hover action
      window.addEventListener('image-star-updated', (e) => {
        if (this.selectedImageMeta && this.selectedImageMeta.image_name === e.detail.imageName) {
          this.selectedImageMeta = { ...this.selectedImageMeta, starred: e.detail.starred };
        }
      });

      // Track items enqueued by other clients (other tabs, scripts, etc.)
      // and handle job-completion / failure events pushed from the server.
      window.addEventListener('ws-gallery-event', (e) => {
        const { event, data } = e.detail;
        if (event === 'queue_item_enqueued') {
          const id = data.item_id;
          if (!this.queueItems.includes(id)) {
            this.queueItems = [...this.queueItems, id];
            this.isGenerating = true;
            this._pollItem(id); // safety-net timeout only
          }
          // Live-append a brand-new row when the tail of the list is loaded
          // and the item matches the current filters.
          if (!this.queueHasMore && !this.queueDetails.some(i => i.item_id === id)
              && this.rowMatchesFilters(data)) {
            this.queueDetails = [...this.queueDetails, data];
            this.queueTotal += 1;
            if ((data.priority_value ?? 1) > 1) this.queuePriorityCount += 1;
          }
        } else if (event === 'queue_item_completed') {
          this._onItemCompleted(data.item_id, data.image_name);
          const row = this.queueDetails.find(i => i.item_id === data.item_id);
          if (row) { row.status = 'completed'; row.output_image_name = data.image_name; }
        } else if (event === 'queue_item_failed') {
          this._onItemFailed(data.item_id, data.error);
          const row = this.queueDetails.find(i => i.item_id === data.item_id);
          if (row) { row.status = 'failed'; row.error = data.error; }
        } else if (event === 'queue_item_cancelled') {
          this._onItemFinished(data.item_id);
          const row = this.queueDetails.find(i => i.item_id === data.item_id);
          if (row) row.status = 'cancelled';
        } else if (event === "queue_updated") {
          // Structural change from the server (prune, move_front, etc.).
          // Reload the queue so all clients see the updated state immediately.
          this.loadQueuePage({ mode: "reset" });
        } else if (event === 'worker_paused') {
          this.isPaused = true;
        } else if (event === 'worker_resumed') {
          this.isPaused = false;
        } else if (event === 'image_deleted') {
          this._removeFromViewHistory(data.image_name);
        } else if (event === 'render_pool_status') {
          this._applyPoolStatus(data);
        } else if (event === 'render_status') {
          this._applyRenderStatus(data);
        } else if (event === 'workspace_switched') {
          this.selectedImage = null;
          this.selectedImageMeta = null;
          this.queueItems = [];
          this.isGenerating = false;
          if (data?.default_board_id) {
            this.targetBoardId = data.default_board_id;
          }
          this.loadQueuePage({ mode: 'reset' });
        }
      });

      // React to gallery reporting its first visible image.
      // The gallery fires this whenever its images array changes (board switch,
      // search, load, add, delete), so we always know what rule 3 should display.
      window.addEventListener('gallery-first-image-changed', (e) => {
        this._galleryFirstImage = e.detail.imageName;
        this._refreshDisplay();
      });

      // When the WebSocket reconnects after a dropout, re-reconcile queue state
      // so we pick up anything that happened while the connection was down.
      window.addEventListener('ws-reconnected', () => {
        this._reconcileQueue();
      });

      // Img2img: receive source image from gallery context menu
      window.addEventListener('set-source-image', (e) => {
        const { name, url, width, height } = e.detail;
        this.sourceImage = { name, url, width, height };
        this.cropRect = { left: 0, top: 0, width, height };
        this.lockAspectRatio = true;
        this._applyIncomingResolution(width, height);
      });

      // Multi-reference: gallery context menu "Add as reference image"
      // (diffusers-ui-2xi.5) → append to the reference tray (primary stays).
      window.addEventListener('add-reference-image', (e) => {
        this.addReferenceFromGallery(e);
      });

      // Reconcile any pending/processing items that were in flight before this
      // page session started (e.g. server restarted, client reconnected).
      await this._reconcileQueue();
      await this.checkLoadedModel();

      // Provide model list to gallery for regenerate-with-different-model feature
      window.addEventListener('request-models-list', async () => {
        try {
          const resp = await fetch('/api/v2/models/');
          const data = await resp.json();
          window.dispatchEvent(new CustomEvent('receive-models-list', {
            detail: { models: data.models },
          }));
        } catch (e) {}
      });
    },

    // ----------------------------------------------------------------
    // UI state persistence
    // ----------------------------------------------------------------

    _restoreUiState() {
      const saved = Persist.get(UI_STATE_KEY, {});
      if (!saved || typeof saved !== 'object') return;

      for (const f of UI_STATE_SCALARS) {
        if (saved[f] !== undefined) this[f] = saved[f];
      }

      if (Array.isArray(saved.activeLoras)) {
        this.activeLoras = saved.activeLoras;
      }
      if (saved.sourceImage && typeof saved.sourceImage.width === 'number') {
        this.sourceImage = saved.sourceImage;
        const { width: sw, height: sh } = saved.sourceImage;
        const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
        if (saved.cropRect && typeof saved.cropRect.left === 'number') {
          this.cropRect = {
            left:   clamp(saved.cropRect.left,   0, Math.max(0, sw - 64)),
            top:    clamp(saved.cropRect.top,    0, Math.max(0, sh - 64)),
            width:  clamp(saved.cropRect.width,  64, sw),
            height: clamp(saved.cropRect.height, 64, sh),
          };
        }
      }
      // Extra references survive only with their primary (the backend needs
      // init_image to send them) — a source-less blob drops them silently.
      if (Array.isArray(saved.referenceImages) && this.sourceImage) {
        this.extraReferences = saved.referenceImages.filter(
          r => r && typeof r.name === 'string');
      }
      if (saved.hfInstall && typeof saved.hfInstall === 'object') {
        if (typeof saved.hfInstall.repoId === 'string')        this.hfInstall.repoId = saved.hfInstall.repoId;
        if (typeof saved.hfInstall.name === 'string')          this.hfInstall.name = saved.hfInstall.name;
        if (typeof saved.hfInstall.base === 'string')          this.hfInstall.base = saved.hfInstall.base;
        if (typeof saved.hfInstall.quantization === 'string')  this.hfInstall.quantization = saved.hfInstall.quantization;
        if (typeof saved.hfInstall.vaeTiling === 'boolean')     this.hfInstall.vaeTiling = saved.hfInstall.vaeTiling;
        if (typeof saved.hfInstall.useCompel === 'boolean')     this.hfInstall.useCompel = saved.hfInstall.useCompel;
        if (typeof saved.hfInstall.cfgLocked === 'boolean')     this.hfInstall.cfgLocked = saved.hfInstall.cfgLocked;
        this.hfInstall._nameAutoFilled = false;
      }

      this.batchCount = Math.max(1, parseInt(this.batchCount) || 1);
      this.priority = this._priorityValue();
      if (typeof saved.aspectRatioValue === 'number' && Number.isFinite(saved.aspectRatioValue) && saved.aspectRatioValue > 0) {
        this._aspectRatioValue = saved.aspectRatioValue;
      } else {
        this._aspectRatioValue = this._validDim(this.width, 512) / this._validDim(this.height, 512);
      }
      this._syncAspectRatioSelection(this.width, this.height);
      this._restoreViewHistory();
    },

    _persistUiState(flush = false) {
      const state = {
        prompt: this.prompt, negativePrompt: this.negativePrompt, seed: this.seed,
        width: this.width, height: this.height, steps: this.steps, cfg: this.cfg,
        cfgRescale: this.cfgRescale, sampler: this.sampler,
        predictionType: this.predictionType, batchCount: this.batchCount,
        priority: this.priority, nullConditioning: this.nullConditioning,
        nagScale: this.nagScale,
        autoSelectLatest: this.autoSelectLatest, showPreview: this.showPreview,
        showInfoOverlay: this.showInfoOverlay, lockAspectRatio: this.lockAspectRatio,
        selectedAspectRatio: this.selectedAspectRatio, aspectRatioValue: this._aspectRatioValue,
        sourceStrength: this.sourceStrength,
        activeTab: this.activeTab, localScanPath: this.localScanPath,
        modelKey: this.modelKey, targetBoardId: this.targetBoardId,
        activeLoras: this.activeLoras, sourceImage: this.sourceImage,
        referenceImages: this.extraReferences,
        cropRect: this.cropRect,
        hfInstall: {
          repoId: this.hfInstall.repoId,
          name: this.hfInstall.name,
          base: this.hfInstall.base,
          quantization: this.hfInstall.quantization,
          vaeTiling: this.hfInstall.vaeTiling,
          useCompel: this.hfInstall.useCompel,
          cfgLocked: this.hfInstall.cfgLocked,
        },
      };
      if (flush) Persist.flush(UI_STATE_KEY, state);
      else Persist.setDebounced(UI_STATE_KEY, state);
    },

    _validateTargetBoard() {
      if (this.targetBoardId
          && !(this._galleries || []).some(g => g.board_id === this.targetBoardId)) {
        this.targetBoardId = null;
      }
    },

    _validateRestoredUiState() {
      if (this.models.length > 0 && !this.models.some(m => m.key === this.modelKey)) {
        this.modelKey = this.models[0].key;
      }
      this._validateTargetBoard();
      if (this.loraEntries.length > 0) {
        const byKey = new Set(this.loraEntries.map(l => l.key));
        this.activeLoras = this.activeLoras
          .map(l => {
            if (l.key && byKey.has(l.key)) return l;
            const legacy = l.key || l.filename;
            const match = this.loraEntries.find(
              e => e.filename === legacy || e.name === legacy
            );
            return match ? { key: match.key, strength: l.strength ?? 1.0 } : null;
          })
          .filter(Boolean);
      }
      // Align resolution step, sampler, and CFG lock with the restored model.
      this._conformToModel();
      this.snapResolution();
      this._syncAspectRatioSelection(this.width, this.height);
      this._effectiveAspectRatio();
    },

    _handleTabChange(tab) {
      clearInterval(this._queueTimer);
      this._queueTimer = null;
      this._detachQueueScroll();
      if (tab === 'queue') {
        this.loadQueueDetails();
        this.$nextTick(() => this._attachQueueScroll());
        this._queueTimer = setInterval(() => {
          if (this.activeTab === 'queue') this.loadQueuePage({ mode: 'reconcile' });
        }, 10000);
      } else if (tab === 'backends') {
        this.loadRenderBackends();
      }
    },

    _attachQueueScroll() {
      if (!this.$refs.queueBody || this._onQueueScroll) return;
      this._onQueueScroll = () => this.onQueueScroll();
      this.$refs.queueBody.addEventListener('scroll', this._onQueueScroll);
    },

    _detachQueueScroll() {
      if (this.$refs.queueBody && this._onQueueScroll) {
        this.$refs.queueBody.removeEventListener('scroll', this._onQueueScroll);
      }
      this._onQueueScroll = null;
    },

    // ----------------------------------------------------------------
    // Queue startup reconciliation
    // ----------------------------------------------------------------

    // On page load, fetch current queue state and start tracking any items
    // that are still pending or actively processing.  This ensures the queue
    // badge, progress indicator, and completion callbacks all work correctly
    // even when the client connects (or reconnects) after jobs were enqueued.
    async _reconcileQueue() {
      try {
        const resp = await fetch('/api/v1/queue/default/?status=pending,processing&limit=1000');
        if (!resp.ok) return;
        const data = await resp.json();
        const active = (data.items || []).filter(
          i => i.status === 'pending' || i.status === 'processing'
        );
        if (active.length > 0) {
          const ids = active.map(i => i.item_id);
          // Merge without duplicating ids already present (e.g. from WS events
          // that arrived between page-load and this fetch completing).
          // Also skip items that already finished THIS session (race-condition
          // guard: queue_item_completed may have arrived while the fetch was in
          // flight, so the server response can contain a stale "processing" row).
          const existingSet = new Set(this.queueItems);
          const newIds = ids.filter(
            id => !existingSet.has(id) && !this._finishedItemIds?.has(id)
          );
          if (newIds.length > 0) {
            this.queueItems = [...this.queueItems, ...newIds];
            this.isGenerating = true;
            // Safety-net timeout for each — completion is normally driven by WS events.
            for (const id of newIds) this._pollItem(id);
          }
        } else {
          // Server has no active items — clear stale frontend tracking state.
          // This handles the case where WS events were missed (reconnect, tab
          // switch) and isGenerating/queueItems got stuck from a prior session.
          if (this.queueItems.length > 0 || this.isGenerating) {
            this.queueItems = [];
            this.isGenerating = false;
            this.previewProgress = 0;
            this._previewDataUrl = null;
            this._currentDisplayName = null;
          }
        }
      } catch (e) {}
    },

    // ----------------------------------------------------------------
    // Generation
    // ----------------------------------------------------------------

    // FastAPI error bodies carry the human message in `detail` (a plain string,
    // or the pydantic validation list). Showing the raw JSON is unreadable.
    async _responseError(resp) {
      const text = await resp.text();
      try {
        const detail = JSON.parse(text)?.detail;
        if (typeof detail === 'string') return detail;
        if (Array.isArray(detail)) {
          return detail.map(d => d?.msg || JSON.stringify(d)).join('; ');
        }
      } catch (e) { /* not JSON — show the body as-is */ }
      return text;
    },

    // Enqueue the current settings at the stated priority plus `priorityOffset`
    // (0 for Generate / ⌘↩, 1 for ⌘⇧↩).
    async generate(priorityOffset = 0) {
      if (this._editingDim) this._commitDimension(this._editingDim);
      this.snapResolution();
      if (!this.modelKey) { this._setError('Please select a model first.'); return; }
      const effectiveBoardId = this.targetBoardId || this._currentBoardId;
      if (!effectiveBoardId) { this._setError('No gallery selected — please wait for the gallery to load or create one on the right panel.'); return; }
      if (this.isEnqueuing) return;

      this.isEnqueuing = true;

      // Expand {a|b|c} brace syntax into prompt variants. The negative prompt
      // expands independently; the cartesian product of both is enqueued.
      const variants = this._expandBraces(this.prompt);
      const negVariants = this._expandBraces(this.negativePrompt);

      // Optimistic placeholders — one per (prompt × negative) combo so the badge reacts immediately.
      const tempIds = variants.flatMap((_, i) =>
        negVariants.map((_, j) => `_opt_${Date.now()}_${i}_${j}`)
      );
      this.queueItems = [...this.queueItems, ...tempIds];

      try {
        const allRealIds = [];
        for (const variant of variants) {
          for (const negVariant of negVariants) {
            const resp = await fetch('/api/v1/queue/default/enqueue_batch', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(this._buildEnqueueBody(priorityOffset, variant, negVariant)),
            });
            if (!resp.ok) throw new Error(await this._responseError(resp));
            const data = await resp.json();
            allRealIds.push(...data.items.map(i => i.item_id));
          }
        }
        // Replace all optimistic placeholders with the real IDs.
        // Use a Set to prevent duplicates in case the ws-gallery-event for
        // queue_item_enqueued arrived before this HTTP response (it would have
        // already added the real ID while the optimistic placeholder was still
        // present, causing a duplicate on the naive spread approach).
        const withoutTemps = this.queueItems.filter(id => !tempIds.includes(id));
        const merged = new Set(withoutTemps);
        for (const id of allRealIds) merged.add(id);
        this.queueItems = [...merged];
        this.isGenerating = true;
      } catch (err) {
        this.queueItems = this.queueItems.filter(id => !tempIds.includes(id));
        this._setError(`Generation failed: ${err.message}`);
      } finally {
        this.isEnqueuing = false;
      }
    },

    // Expand InvokeAI-style {a|b|c} brace syntax into all prompt variants.
    // Multiple brace groups create the cartesian product:
    //   "a {photo|sketch} of a {cat|dog}" → 4 variants.
    // If the prompt has no brace groups, returns [prompt].
    _expandBraces(prompt) {
      const re = /\{([^{}]*\|[^{}]*)\}/;   // matches {x|y…} (at least one pipe, no nested {})
      const match = re.exec(prompt);
      if (!match) return [prompt];
      const alternatives = match[1].split('|');
      return alternatives.flatMap(alt => {
        const replaced = prompt.slice(0, match.index) + alt + prompt.slice(match.index + match[0].length);
        return this._expandBraces(replaced);
      });
    },

    // Total number of items that will be enqueued given current prompt,
    // negative prompt, and batchCount.
    _totalGenCount() {
      return this._expandBraces(this.prompt).length
           * this._expandBraces(this.negativePrompt).length
           * this.batchCount;
    },

    // Build the enqueue_batch request body. Ordering is driven by
    // `batch.priority`: the stated priority plus `priorityOffset` (0 for
    // Generate / ⌘↩, 1 for ⌘⇧↩).
    _buildEnqueueBody(priorityOffset = 0, promptOverride = null, negOverride = null) {
      const batch = {
        prompt: promptOverride ?? this.prompt,
        negative_prompt: negOverride ?? this.negativePrompt,
        seed: this.seed, width: this.width, height: this.height,
        steps: this.steps, cfg: this.cfgLock() ?? this.cfg,
        cfg_rescale_multiplier: this.cfgRescale,
        sampler: this.sampler,
        prediction_type: this.predictionType,
        null_conditioning: this.nullConditioning,
        // NAG (diffusers-ui-cx3): always sent; the backend only applies it on a
        // nag-capable base when CFG-free + non-blank negative + nag_scale>1.
        nag_scale: this.nagScale,
        nag_tau: this.nagTau,
        nag_alpha: this.nagAlpha,
        model_key: this.modelKey,
        board_id: this.targetBoardId || this._currentBoardId,
        count: this.batchCount,
        priority: this._priorityValue() + (Number(priorityOffset) || 0),
      };
      if (this.sourceImage) {
        batch.init_image = this.sourceImage.name;
        batch.strength = this.sourceStrength;
        batch.source_width = this.sourceImage.width;
        batch.source_height = this.sourceImage.height;
      }
      // Multi-reference editing (diffusers-ui-2xi.5): the ordered extra
      // reference filenames, sent only with a primary source (the backend
      // 422s references without one, and only reference_edit bases accept
      // them). Kept out of the payload when empty so t2i batches are unchanged.
      if (this.extraReferences.length > 0 && this.sourceImage) {
        batch.reference_images = this.extraReferences.map(r => r.name);
      }
      if (this.sourceImage && this.cropRect) {
        const q = this._quantizedCropRect();
        if (q) {
          batch.crop_left   = q.left / this.sourceImage.width;
          batch.crop_top    = q.top / this.sourceImage.height;
          batch.crop_width  = q.width / this.sourceImage.width;
          batch.crop_height = q.height / this.sourceImage.height;
        }
      }
        if (this.activeLoras.length > 0) {
          batch.lora_keys = this.activeLoras.map(l => l.key);
          batch.lora_strengths = this.activeLoras.map(l => l.strength);
        }
      if (this.genCaps().mediaType === 'video') {
        const caps = this.genCaps();
        batch.num_frames = snapVideoFrames(this.numFrames, caps);
        batch.fps = Math.max(1, Math.round(Number(this.fps) || caps.defaultFps || 24));
      }
      return { batch };
    },

    // The stated queue rank: an integer >= 1 (higher runs earlier).
    _priorityValue() {
      const n = parseInt(this.priority, 10);
      return Number.isFinite(n) ? Math.max(1, n) : 1;
    },

    async _pollItem(itemId) {
      // DEPRECATED — completion is now driven by WS events (queue_item_completed /
      // queue_item_failed / queue_item_cancelled).  This method is kept as a
      // safety-net fallback: if a WS event is missed for any reason the item
      // will be cleared after a 5-minute timeout so isGenerating doesn't get stuck.
      const TIMEOUT_MS = 5 * 60 * 1000;
      await new Promise(r => setTimeout(r, TIMEOUT_MS));
      // If still tracked after the timeout, force-clear it.
      if (this.queueItems.includes(itemId)) {
        this._onItemFinished(itemId);
      }
    },

    // Called via WS event when a job completes successfully.
    _onItemCompleted(itemId, imageName) {
      if (this.autoSelectLatest && imageName) {
        this.selectedImageName = imageName;
        this._recordViewHistory(imageName);
        this._loadImageMeta(imageName);
      }
      this._onItemFinished(itemId);
    },

    // Called via WS event when a job fails.
    _onItemFailed(itemId, error) {
      if (error) this._setError(`Job failed: ${error}`);
      this._onItemFinished(itemId);
    },

    // Shared cleanup: remove item from tracking and, when nothing is left in
    // flight, reset generating state and refresh the display.
    _onItemFinished(itemId) {
      // Record as finished so _reconcileQueue won't re-add it if a stale server
      // response races with this completion event.
      this._finishedItemIds?.add(itemId);
      this.queueItems = this.queueItems.filter(id => id !== itemId);
      if (this.queueItems.length === 0) {
        this.isGenerating = false;
        this.previewProgress = 0;
        this._previewDataUrl = null;
        this._currentDisplayName = null;
        this._refreshDisplay();
      }
    },

    // ----------------------------------------------------------------
    // Img2img
    // ----------------------------------------------------------------

    async uploadSourceImage() {
      return new Promise((resolve) => {
        const input = document.createElement('input');
        input.type = 'file';
        input.accept = 'image/*';
        input.onchange = async () => {
          const file = input.files?.[0];
          if (!file) return resolve();
          try {
            const formData = new FormData();
            formData.append('file', file);
            const resp = await fetch('/api/v1/images/upload-source', {
              method: 'POST',
              body: formData,
            });
            if (!resp.ok) { this._setError('Upload failed'); return resolve(); }
            const data = await resp.json();
            this.sourceImage = {
              name: data.image_name,
              url: `/api/v1/images/i/${data.image_name}/full`,
              width: data.width,
              height: data.height,
            };
            this.cropRect = { left: 0, top: 0, width: data.width, height: data.height };
            this.lockAspectRatio = true;
            this._applyIncomingResolution(data.width, data.height);
          } catch (e) {
            this._setError('Upload failed');
          }
          resolve();
        };
        input.click();
      });
    },

    clearSourceImage() {
      this.sourceImage = null;
      this.cropRect = null;
      this.extraReferences = [];
      this.lockAspectRatio = false;
      this._applyIncomingResolution(512, 512);
    },

    // ----------------------------------------------------------------
    // Multi-reference editing (diffusers-ui-2xi.5)
    // ----------------------------------------------------------------
    // A reference_edit base (FLUX.2 Klein) concatenates image=[primary, …extra]
    // as multiple conditioning references for ONE generation. The tray holds the
    // ordered extras after the primary (sourceImage). Controls are hidden for
    // bases that don't use the mode, so these are guarded on genCaps().

    // "Add reference…" — uploads a file, then appends it to the tray.
    async addReferenceImage() {
      return new Promise((resolve) => {
        const input = document.createElement('input');
        input.type = 'file';
        input.accept = 'image/*';
        input.onchange = async () => {
          const file = input.files?.[0];
          if (!file) return resolve();
          try {
            const formData = new FormData();
            formData.append('file', file);
            const resp = await fetch('/api/v1/images/upload-source', {
              method: 'POST', body: formData,
            });
            if (!resp.ok) { this._setError('Reference upload failed'); return resolve(); }
            const data = await resp.json();
            this._pushReference({
              name: data.image_name,
              url: `/api/v1/images/i/${data.image_name}/full`,
              width: data.width, height: data.height,
            });
          } catch (e) {
            this._setError('Reference upload failed');
          }
          resolve();
        };
        input.click();
      });
    },

    // From the gallery context menu ("Add as reference image"):
    // {name, url, width, height} detail mirrors set-source-image.
    addReferenceFromGallery(e) {
      const { name, url, width, height } = e.detail || {};
      if (!name) return;
      if (this.genCaps().img2imgImpl !== 'reference_edit') {
        this._setError('Multi-reference editing needs a reference_edit model (FLUX.2 Klein).');
        return;
      }
      if (!this.sourceImage) {
        this._setError('Set the primary img2img source first — references are ordered after it.');
        return;
      }
      this._pushReference({ name, url, width, height });
    },

    _pushReference(ref) {
      // De-dup: never the primary, never already in the tray (the first copy
      // keeps its position — order is the conditioning order).
      if (this.sourceImage && this.sourceImage.name === ref.name) return;
      if (this.extraReferences.some(r => r.name === ref.name)) return;
      this.extraReferences.push(ref);
    },

    removeReference(index) {
      this.extraReferences.splice(index, 1);
    },

    // Move a reference one slot earlier in the conditioning order.
    moveReferenceLeft(index) {
      if (index <= 0) return;
      const arr = this.extraReferences;
      [arr[index - 1], arr[index]] = [arr[index], arr[index - 1]];
    },

    // ----------------------------------------------------------------
    // LoRA management
    // ----------------------------------------------------------------

    async fetchLoras() {
      try {
        const resp = await fetch('/api/v1/loras/');
        if (!resp.ok) return;
        this.loraEntries = await resp.json();
      } catch (e) {}
    },

    async loadEmbeddings() {
      try {
        const resp = await fetch('/api/v1/training/embeddings');
        if (!resp.ok) return;
        this.embeddings = await resp.json();
      } catch (e) {}
    },

    loraDisplayName(keyOrLegacy) {
      const entry = this.loraEntries.find(
        l => l.key === keyOrLegacy || l.filename === keyOrLegacy || l.name === keyOrLegacy
      );
      return entry ? entry.name : keyOrLegacy;
    },

    loraDisplayPath(keyOrLegacy) {
      const entry = this.loraEntries.find(
        l => l.key === keyOrLegacy || l.filename === keyOrLegacy || l.name === keyOrLegacy
      );
      return entry ? entry.path : keyOrLegacy;
    },

    // The picker is an editable combobox, so whatever the user typed has to be
    // mapped back onto a registered LoRA key before it can be enqueued. An exact
    // key, display name, filename, stem (in any case), or a substring that
    // matches exactly one registered LoRA all resolve; anything else returns null.
    resolveLoraKey(query) {
      const q = (query || '').trim().toLowerCase();
      if (!q) return null;
      const stripExt = (f) => f.replace(/\.(safetensors|pt)$/i, '');
      const exact = this.loraEntries.find(l =>
        (l.key || '').toLowerCase() === q
        || (l.name || '').toLowerCase() === q
        || (l.filename || '').toLowerCase() === q
        || stripExt((l.filename || '').toLowerCase()) === q
      );
      if (exact) return exact.key;
      const hits = this.loraEntries.filter(l =>
        (l.name || '').toLowerCase().includes(q)
        || (l.filename || '').toLowerCase().includes(q)
        || (l.path || '').toLowerCase().includes(q)
      );
      return hits.length === 1 ? hits[0].key : null;
    },

    addLora(query) {
      const key = this.resolveLoraKey(query);
      if (!key) {
        const typed = (query || '').trim();
        if (typed) {
          this._setError(`LoRA "${typed}" is not installed ` +
            `(${this.loraEntries.length} LoRA(s) registered)`);
        }
        return;
      }
      this._loraQuery = '';
      if (this.activeLoras.some(l => l.key === key)) return;  // already listed
      this.activeLoras.push({ key, strength: 1.0 });
      this._persistUiState();
    },

    startLoraEdit(lora) {
      this.loraEditingKey = lora.key;
      this.loraEditName = lora.name;
      this.$nextTick(() => {
        document.getElementById(`lora-name-input-${lora.key}`)?.focus();
      });
    },

    async commitLoraRename(key) {
      const name = this.loraEditName.trim();
      this.loraEditingKey = null;
      if (!name) return;
      const current = this.loraEntries.find(l => l.key === key);
      if (current && current.name === name) return;
      try {
        const resp = await fetch(`/api/v1/loras/${key}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name }),
        });
        if (!resp.ok) throw new Error(await this._responseError(resp));
        await this.fetchLoras();
      } catch (e) { this._setError(`Rename LoRA failed: ${e.message}`); }
    },

    async deleteLora(key) {
      if (!confirm('Deregister this LoRA? (Files on disk will not be deleted.)')) return;
      try {
        const resp = await fetch(`/api/v1/loras/${key}`, { method: 'DELETE' });
        if (!resp.ok) throw new Error(await this._responseError(resp));
        this.activeLoras = this.activeLoras.filter(l => l.key !== key);
        await this.fetchLoras();
      } catch (e) { this._setError(`Could not deregister LoRA: ${e.message}`); }
    },

    removeLora(index) {
      this.activeLoras.splice(index, 1);
      this._persistUiState();
    },

    // Takes the slider value, a typed number, or a preset (0 / 1). Clamped to
    // the range input's bounds so slider and text field can never disagree.
    updateLoraStrength(index, value) {
      const strength = parseFloat(value);
      if (!Number.isFinite(strength)) return;
      this.activeLoras[index].strength = Math.min(2, Math.max(-1, strength));
      this._persistUiState();
    },

    // The strength field only writes state on 'change' (blur, or the browser's
    // Enter commit) — but the Cmd+Enter shortcut preventDefaults its keydown,
    // which cancels that commit, so a freshly typed weight would never reach
    // the batch. Push the focused field's live value through
    // updateLoraStrength (the single write path: ignores garbage, clamps)
    // before generate() reads activeLoras. No-op unless the strength field
    // itself has focus.
    _commitFocusedLoraStrength() {
      const el = document.activeElement;
      if (!el?.classList?.contains('lora-strength-value')) return;
      const idx = Number(el.dataset.loraIndex);
      if (!Number.isInteger(idx) || !this.activeLoras[idx]) return;
      this.updateLoraStrength(idx, el.value);
    },

    // True when the strength sits exactly on a preset — highlights the 0/1
    // button so "off" and "as trained" are readable at a glance.
    loraStrengthIs(lora, value) {
      return Math.abs((lora?.strength ?? 0) - value) < 1e-6;
    },

    // ----------------------------------------------------------------
    // Crop modal
    // ----------------------------------------------------------------

    async openCropModal() {
      console.log('crop: openCropModal', { sourceImage: this.sourceImage, cropRect: this.cropRect });
      this._showCropModal = true;
      await this.$nextTick();
      const img = this.$refs?.cropImg;
      console.log('crop: after $nextTick', { img, complete: img?.complete, clientWidth: img?.clientWidth, naturalWidth: img?.naturalWidth });
      if (img && !img.complete) {
        await new Promise(resolve => { img.onload = resolve; img.onerror = resolve; });
        console.log('crop: image loaded via onload', { clientWidth: img.clientWidth, naturalWidth: img.naturalWidth });
      }
      this._refreshCropOverlay();
    },

    _refreshCropOverlay() {
      console.log('crop: _refreshCropOverlay');
      const container = this.$refs?.cropContainer;
      const svg = container?.querySelector('svg.crop-overlay');
      if (!svg || !this.cropRect || !this.sourceImage) return;

      if (this.$refs?.cropImg) {
        this.$refs.cropImg.offsetHeight; // force reflow
      }

      const scale = this._cropDisplayScale();
      console.log('crop: _refreshCropOverlay scale', scale);
      if (!scale || !isFinite(scale)) return;

      const r = this._scaledRect(this.cropRect);
      const q = this._scaledRect(this._quantizedCropRect());
      const hs = 10, half = hs / 2;

      function set(id, attrs) {
        const el = svg.querySelector(id);
        if (!el) return;
        for (const [k, v] of Object.entries(attrs)) {
          el.setAttribute(k, v);
        }
      }

      // Free rect
      if (r) {
        set('.crop-rect-free', { x: r.left, y: r.top, width: r.width, height: r.height });
      }
      // Quantized rect
      if (q) {
        set('.crop-rect-quantized', { x: q.left, y: q.top, width: q.width, height: q.height });
      }
      // Handles
      if (r) {
        const cursors = {
          nw: 'nwse-resize', ne: 'nesw-resize',
          sw: 'nesw-resize', se: 'nwse-resize',
          n: 'ns-resize', s: 'ns-resize',
          e: 'ew-resize', w: 'ew-resize',
        };
        const positions = {
          nw: { x: r.left - half, y: r.top - half },
          ne: { x: r.left + r.width - half, y: r.top - half },
          sw: { x: r.left - half, y: r.top + r.height - half },
          se: { x: r.left + r.width - half, y: r.top + r.height - half },
          n:  { x: r.left + r.width / 2 - half, y: r.top - half },
          s:  { x: r.left + r.width / 2 - half, y: r.top + r.height - half },
          e:  { x: r.left + r.width - half, y: r.top + r.height / 2 - half },
          w:  { x: r.left - half, y: r.top + r.height / 2 - half },
        };
        for (const [dir, pos] of Object.entries(positions)) {
          set(`.crop-handle[data-handle="${dir}"]`, {
            x: pos.x, y: pos.y, width: hs, height: hs, cursor: cursors[dir],
          });
        }
      }
    },

    closeCropModal() {
      this._showCropModal = false;
      this._cropDragState = null;
    },

    _quantizedCropRect() {
      if (!this.cropRect) return null;
      const s = this.resolutionStep;
      const { left, top, width, height } = this.cropRect;
      const cx = left + width / 2;
      const cy = top + height / 2;
      const qw = Math.max(64, Math.round(width / s) * s);
      const qh = Math.max(64, Math.round(height / s) * s);
      return {
        left: cx - qw / 2,
        top: cy - qh / 2,
        width: qw,
        height: qh,
      };
    },

    // Return inline style for the left-panel thumbnail so only the
    // crop‑rect portion of the source image is visible.
    // When there is no crop (full‑image) we fall back to cover/center.
    _thumbnailBgStyle() {
      if (!this.sourceImage) return {};
      const s = this.sourceImage;
      if (!this.cropRect
        || (this.cropRect.left === 0 && this.cropRect.top === 0
            && this.cropRect.width === s.width && this.cropRect.height === s.height)) {
        return {
          backgroundImage: `url(${s.url})`,
          backgroundSize: 'cover',
          backgroundPosition: 'center',
          backgroundRepeat: 'no-repeat',
        };
      }
      const c = this.cropRect;
      const scale = Math.min(48 / c.width, 48 / c.height);
      return {
        backgroundImage: `url(${s.url})`,
        backgroundSize: `${s.width * scale}px ${s.height * scale}px`,
        backgroundPosition: `${-c.left * scale + (48 - c.width * scale) / 2}px ${-c.top * scale + (48 - c.height * scale) / 2}px`,
        backgroundRepeat: 'no-repeat',
      };
    },

    _cropDisplayScale() {
      const img = this.$refs?.cropImg;
      if (!img || !this.sourceImage) return 1;
      const scale = (img.clientWidth || img.naturalWidth || 0) / this.sourceImage.width;
      console.log('crop: _cropDisplayScale', { clientWidth: img.clientWidth, naturalWidth: img.naturalWidth, sourceW: this.sourceImage.width, scale });
      return scale;
    },

    _scaledRect(rect) {
      if (!rect || !this.sourceImage) { console.log('crop: _scaledRect null', { rect: !!rect, sourceImage: !!this.sourceImage }); return null; }
      const scale = this._cropDisplayScale();
      if (!scale || !isFinite(scale)) { console.log('crop: _scaledRect bad scale', { scale }); return null; }
      return {
        left: rect.left * scale,
        top: rect.top * scale,
        width: rect.width * scale,
        height: rect.height * scale,
      };
    },

    onCropMouseDown(e) {
      const handle = e.target.dataset.handle;
      const rect = this.cropRect;
      if (!rect || !this.sourceImage) return;

      const container = this.$refs.cropContainer;
      const cr = container.getBoundingClientRect();
      const scale = this._cropDisplayScale();
      const mx = (e.clientX - cr.left) / scale;
      const my = (e.clientY - cr.top) / scale;

      if (handle) {
        this._cropDragState = { type: 'resize', handle, startX: mx, startY: my, startRect: { ...rect } };
      } else {
        this._cropDragState = { type: 'drag', startX: mx, startY: my, startRect: { ...rect } };
      }

      this._cropMoveHandler = (ev) => this._onCropMouseMove(ev);
      this._cropUpHandler = () => this._onCropMouseUp();
      document.addEventListener('mousemove', this._cropMoveHandler);
      document.addEventListener('mouseup', this._cropUpHandler);
    },

    _onCropMouseMove(e) {
      const state = this._cropDragState;
      if (!state) return;
      const container = this.$refs.cropContainer;
      const cr = container.getBoundingClientRect();
      const scale = this._cropDisplayScale();
      const mx = (e.clientX - cr.left) / scale;
      const my = (e.clientY - cr.top) / scale;
      const dx = mx - state.startX;
      const dy = my - state.startY;
      const r = state.startRect;

      let newRect;
      if (state.type === 'drag') {
        newRect = {
          left: Math.max(0, Math.min(r.left + dx, this.sourceImage.width - r.width)),
          top: Math.max(0, Math.min(r.top + dy, this.sourceImage.height - r.height)),
          width: r.width,
          height: r.height,
        };
      } else {
        newRect = this._computeResizeRect(r, state.handle, dx, dy);
      }
      this.cropRect = newRect;
      this._refreshCropOverlay();
      if (state.type === 'resize') this._syncOutputToCropAspect();
    },

    _onCropMouseUp() {
      this._cropDragState = null;
      if (this._cropMoveHandler) {
        document.removeEventListener('mousemove', this._cropMoveHandler);
        document.removeEventListener('mouseup', this._cropUpHandler);
        this._cropMoveHandler = null;
        this._cropUpHandler = null;
      }
    },

    _syncOutputToCropAspect() {
      if (!this.cropRect) return;
      const aspect = this.cropRect.width / this.cropRect.height;
      const { width, height } = this._dimensionsForRatio(this.width * this.height, aspect);
      this.width = width;
      this.height = height;
      this._aspectRatioValue = aspect;
      this._syncAspectRatioSelection(width, height);
    },

    _computeResizeRect(r, handle, dx, dy) {
      let { left, top, width, height } = r;
      const minSize = 64;
      const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));

      switch (handle) {
        case 'nw': left += dx; top += dy; width -= dx; height -= dy; break;
        case 'ne': top += dy; width += dx; height -= dy; break;
        case 'sw': left += dx; width -= dx; height += dy; break;
        case 'se': width += dx; height += dy; break;
        case 'n':  top += dy; height -= dy; break;
        case 's':  height += dy; break;
        case 'w':  left += dx; width -= dx; break;
        case 'e':  width += dx; break;
      }

      if (width < minSize) {
        if (handle === 'nw' || handle === 'sw' || handle === 'w') left -= minSize - width;
        width = minSize;
      }
      if (height < minSize) {
        if (handle === 'nw' || handle === 'ne' || handle === 'n') top -= minSize - height;
        height = minSize;
      }

      const sw = this.sourceImage.width;
      const sh = this.sourceImage.height;
      left = clamp(left, 0, sw - width);
      top = clamp(top, 0, sh - height);
      width = clamp(width, minSize, sw);
      height = clamp(height, minSize, sh);

      return { left, top, width, height };
    },

    // ----------------------------------------------------------------
    // Error helpers
    // ----------------------------------------------------------------

    // Set an error message: shows the toast, auto-hides after 10 s, logs it.
    _setError(msg) {
      if (!msg) return;
      const timeStr = new Date().toLocaleTimeString();
      this.errorMessage = msg;
      this._errorExpanded = false;
      this.errorLog.unshift({ message: msg, timeStr });
      clearTimeout(this._errorTimer);
      this._errorTimer = setTimeout(() => { this.errorMessage = null; }, 10_000);
    },

    // Dismiss the toast immediately (e.g. user clicks ×).
    _dismissError() {
      clearTimeout(this._errorTimer);
      this._errorTimer = null;
      this.errorMessage = null;
      this._errorExpanded = false;
    },

    // ----------------------------------------------------------------
    // Adopt settings
    // ----------------------------------------------------------------

    adoptSettings(what) {
      const meta = this.selectedImageMeta;
      if (!meta) return;
      if (what === 'all') {
        if (meta.model_key || meta.model_name) {
          this.selectModel(meta.model_key || '', { applyDefaults: false, fallbackName: meta.model_name || '' });
        }
      } else if (what === 'model') {
        if (meta.model_key || meta.model_name) {
          this.selectModel(meta.model_key || '', { fallbackName: meta.model_name || '' });
        }
      }
      if (what === 'all' || what === 'positive')  { this.prompt = meta.prompt || ''; }
      // The CFG-null choice is part of the negative condition, so it rides with it.
      if (what === 'all' || what === 'negative')  {
        this.negativePrompt = meta.negative_prompt || '';
        this.nullConditioning = meta.null_conditioning || 'trained';
      }
      if (what === 'all' || what === 'prompt')    { this.prompt = meta.prompt || ''; this.negativePrompt = meta.negative_prompt || ''; }
      if (what === 'all' || what === 'loras')     {
        const keys = meta.lora_keys || [];
        const strengths = meta.lora_strengths || [];
        this.activeLoras = keys.map((k, i) => {
          const match = this.loraEntries.find(
            l => l.key === k || l.filename === k || l.name === k
          );
          return { key: match ? match.key : k, strength: strengths[i] ?? 1.0 };
        });
      }
      if (what === 'all' || what === 'size')    { this._applyIncomingResolution(meta.width, meta.height); }
      if (what === 'all' || what === 'frames')  { if (meta.num_frames != null) this.numFrames = meta.num_frames; }
      if (what === 'all' || what === 'fps')     { if (meta.fps != null) this.fps = meta.fps; }
      if (what === 'all' || what === 'seed')    { this.seed = meta.seed; }
      if (what === 'all' || what === 'steps')   {
        this.steps = meta.steps; this.cfg = meta.cfg;
        this.cfgRescale = meta.cfg_rescale_multiplier; this.sampler = meta.sampler;
        this.predictionType = meta.prediction_type || 'default';
        this._coerceSamplerToBase(); this._coerceCfgToModel();
        // NAG strength rides with the sampling settings only when the image
        // recorded it (nag_scale present ⇒ NAG drove the render). A non-NAG
        // image leaves the user's current strength untouched.
        if (meta.nag_scale != null) this.nagScale = meta.nag_scale;
        if (meta.nag_tau != null)   this.nagTau = meta.nag_tau;
        if (meta.nag_alpha != null) this.nagAlpha = meta.nag_alpha;
      }
      if (what === 'all') {
        this._conformToModel();
      }
      if (what === 'all' && meta.source_image) {
        this.sourceImage = {
          name: meta.source_image,
          url: `/api/v1/images/i/${meta.source_image}/full`,
          width: meta.source_width || 512,
          height: meta.source_height || 512,
        };
        this.sourceStrength = meta.strength ?? 0.75;
        if (meta.crop_width > 0) {
          this.cropRect = {
            left: Math.round(meta.crop_left * meta.source_width),
            top: Math.round(meta.crop_top * meta.source_height),
            width: Math.round(meta.crop_width * meta.source_width),
            height: Math.round(meta.crop_height * meta.source_height),
          };
        } else {
          this.cropRect = {
            left: 0,
            top: 0,
            width: meta.source_width || 512,
            height: meta.source_height || 512,
          };
        }
        // Extra references ride with the primary (diffusers-ui-2xi.5): adopt
        // rebuilds the tray from the copied names recorded on the render.
        this.extraReferences = (meta.reference_images || []).map(n => ({
          name: n,
          url: `/api/v1/images/i/${n}/full`,
          width: null, height: null,
        }));
      } else if (what === 'all') {
        this.sourceImage = null;
        this.cropRect = null;
        this.extraReferences = [];
      }
    },

    selectImageFromEvent(event) {
      const { imageName, fromHistory } = event.detail;
      this.selectedImageName = imageName || null;
      if (imageName) {
        if (!fromHistory) this._recordViewHistory(imageName);
        this._loadImageMeta(imageName);
      } else {
        this.selectedImageMeta = null;
        this.imageLoading = false;
      }
      this._refreshDisplay();
    },

    // ----------------------------------------------------------------
    // Image view history (forward / backward navigation)
    // ----------------------------------------------------------------

    canGoBack() {
      return this._viewHistoryIdx > 0;
    },

    canGoForward() {
      return this._viewHistoryIdx >= 0 && this._viewHistoryIdx < this._viewHistory.length - 1;
    },

    goBack() {
      this._navigateHistory(-1);
    },

    goForward() {
      this._navigateHistory(1);
    },

    _navigateHistory(delta) {
      const nextIdx = this._viewHistoryIdx + delta;
      if (nextIdx < 0 || nextIdx >= this._viewHistory.length) return;
      this._viewHistoryIdx = nextIdx;
      this._persistViewHistory();
      const imageName = this._viewHistory[nextIdx];
      this.selectedImageName = imageName;
      this._loadImageMeta(imageName);
      this._refreshDisplay();
      window.dispatchEvent(new CustomEvent('select-image', {
        detail: { imageName, fromHistory: true },
      }));
    },

    clearViewHistory() {
      this._viewHistory = [];
      this._viewHistoryIdx = -1;
      this._persistViewHistory(true);
    },

    _restoreViewHistory() {
      const saved = Persist.get(VIEW_HISTORY_KEY, null);
      if (!saved || !Array.isArray(saved.items)) return;
      const items = saved.items.filter(n => typeof n === 'string' && n.length > 0).slice(-200);
      const rawIdx = parseInt(saved.index, 10);
      const idx = items.length === 0
        ? -1
        : (Number.isFinite(rawIdx) ? Math.max(0, Math.min(rawIdx, items.length - 1)) : items.length - 1);
      this._viewHistory = items;
      this._viewHistoryIdx = idx;
      this._notifyViewHistoryUpdated();
    },

    _persistViewHistory(flush = false) {
      const payload = { items: this._viewHistory, index: this._viewHistoryIdx };
      if (flush) Persist.flush(VIEW_HISTORY_KEY, payload);
      else Persist.setDebounced(VIEW_HISTORY_KEY, payload);
      this._notifyViewHistoryUpdated();
    },

    _notifyViewHistoryUpdated() {
      window.dispatchEvent(new CustomEvent('view-history-updated', {
        detail: { items: [...this._viewHistory], index: this._viewHistoryIdx },
      }));
    },

    _recordViewHistory(imageName) {
      if (!imageName) return;
      if (this._viewHistoryIdx >= 0 && this._viewHistory[this._viewHistoryIdx] === imageName) {
        return;
      }
      const next = this._viewHistory.slice(0, this._viewHistoryIdx + 1);
      next.push(imageName);
      const MAX_HISTORY = 200;
      if (next.length > MAX_HISTORY) {
        next.splice(0, next.length - MAX_HISTORY);
      }
      this._viewHistory = next;
      this._viewHistoryIdx = next.length - 1;
      this._persistViewHistory();
    },

    _removeFromViewHistory(imageName) {
      if (!imageName || this._viewHistory.length === 0) return;
      const next = [];
      let nextIdx = -1;
      for (let i = 0; i < this._viewHistory.length; i++) {
        const name = this._viewHistory[i];
        if (name === imageName) {
          if (i <= this._viewHistoryIdx && next.length > 0) {
            nextIdx = next.length - 1;
          }
          continue;
        }
        if (next.length > 0 && next[next.length - 1] === name) {
          if (i === this._viewHistoryIdx) nextIdx = next.length - 1;
          continue;
        }
        next.push(name);
        if (i === this._viewHistoryIdx) nextIdx = next.length - 1;
      }
      if (nextIdx === -1 && next.length > 0 && this._viewHistoryIdx >= 0) {
        nextIdx = 0;
      }
      this._viewHistory = next;
      this._viewHistoryIdx = nextIdx;
      this._persistViewHistory();
    },

    // ----------------------------------------------------------------
    // Display priority logic
    // ----------------------------------------------------------------

    // Implements the canonical display priority:
    //   1. Generation in progress + showPreview + preview frame available → keep preview
    //   2. Image selected in gallery → show it
    //   3. Gallery has images → show first one
    //   4. Nothing → blank
    // Call this whenever any of the above inputs change.
    _refreshDisplay() {
      // Rule 1 — live preview takes over during generation (handled directly by
      // connectPreview for performance; we just guard against overriding it here)
      if (this.isGenerating && this.showPreview && this._previewDataUrl) return;

      // Rules 2 & 3 — show the selected image, or fall back to the first gallery image
      const imageName = this.selectedImageName || this._galleryFirstImage;
      if (imageName) {
        if (this._currentDisplayName !== imageName) {
          this._loadAndShowImage(imageName);
        }
        return;
      }

      // Rule 4 — nothing to show
      this.displaySrc = null;
      this._currentDisplayName = null;
    },

    isVideoDisplayActive() {
      if (!this.displaySrc) return false;
      if (this.isGenerating && this.showPreview && this._previewDataUrl && this.displaySrc === this._previewDataUrl) {
        return false;
      }
      if (this.selectedImageMeta?.media_type === 'video') return true;
      return typeof this._currentDisplayName === 'string' && this._currentDisplayName.toLowerCase().endsWith('.mp4');
    },

    _loadAndShowImage(imageName) {
      this._currentDisplayName = imageName;
      if (this._viewHistory.length === 0) this._recordViewHistory(imageName);

      if (typeof imageName === 'string' && imageName.toLowerCase().endsWith('.mp4')) {
        this.imageLoading = false;
        this.displaySrc = `/api/v1/images/i/${imageName}/full`;
        this.$nextTick(() => {
          const videoEl = this.$refs?.mainVideo;
          if (videoEl) {
            try {
              videoEl.pause();
              videoEl.currentTime = 0;
              videoEl.load();
              const p = videoEl.play();
              if (p && typeof p.catch === 'function') p.catch(() => {});
            } catch (_) {}
          }
        });
        return;
      }

      this.imageLoading = true;
      // Show thumbnail immediately for responsive feel
      this.displaySrc = `/api/v1/images/i/${imageName}/thumbnail`;

      const fullUrl = `/api/v1/images/i/${imageName}/full`;
      const img = new Image();
      img.onload = () => {
        if (this._currentDisplayName === imageName) {
          this.displaySrc = fullUrl;
          this.imageLoading = false;
        }
      };
      img.onerror = () => {
        if (this._currentDisplayName === imageName) this.imageLoading = false;
      };
      img.src = fullUrl;
    },

    async _loadImageMeta(imageName) {
      try {
        const [metaResp, galleryResp] = await Promise.all([
          fetch(`/api/v1/images/i/${imageName}/metadata`),
          fetch(`/api/v1/images/i/${imageName}/gallery`),
        ]);
        if (metaResp.ok) {
          const meta = await metaResp.json();
          if (galleryResp.ok) {
            const gallery = await galleryResp.json();
            meta.board_id = gallery.board_id;
            meta.board_name = gallery.board_name;
          }
          this.selectedImageMeta = meta;
        }
      } catch (e) {}
    },

    async toggleStar() {
      const imageName = this.selectedImageMeta?.image_name || this.selectedImageName || this._currentDisplayName;
      if (!imageName) return;
      const newStarred = !(this.selectedImageMeta?.image_name === imageName && this.selectedImageMeta.starred);
      try {
        const resp = await fetch(`/api/v1/images/i/${encodeURIComponent(imageName)}/star?starred=${newStarred}`, { method: 'PATCH' });
        if (resp.ok) {
          const updated = await resp.json();
          if (this.selectedImageMeta && this.selectedImageMeta.image_name === imageName) {
            this.selectedImageMeta = { ...this.selectedImageMeta, ...updated };
          } else {
            this.selectedImageMeta = updated;
          }
          window.dispatchEvent(new CustomEvent('image-star-updated', {
            detail: { imageName, starred: updated.starred },
          }));
        }
      } catch (e) { this._setError('Could not update star.'); }
    },

    async _handleQueueUpdated({ detail }) {
      // Debounce queue_updated broadcasts — only one reload at a time, in case
      // multiple mutations fire in quick succession (e.g. cancel_all then prune).
      clearTimeout(this._queueUpdatedTimer);
      this._queueUpdatedTimer = setTimeout(() => {
        this.loadQueuePage({ mode: 'reset' });
        this._queueUpdatedTimer = null;
      }, 300);
    },

    // ----------------------------------------------------------------
    // Queue
    // ----------------------------------------------------------------

    async clearQueue() {
      if (this.clearPending) return;
      this.clearPending = true;
      try {
        await fetch('/api/v1/queue/default/clear', { method: 'PUT' });
        this.queueItems = [];
        await this.loadQueuePage({ mode: 'reset' });
      } catch (e) { this._setError('Could not clear queue.'); } finally {
        this.clearPending = false;
      }
    },

    async cancelGeneration() {
      if (this.cancelRequested) return;
      this.cancelRequested = true;
      try {
        await fetch('/api/v1/queue/default/cancel_current', { method: 'PUT' });
      } catch (e) {
        this._setError('Could not cancel generation.');
      } finally {
        this.cancelRequested = false;
      }
    },

    async togglePause() {
      if (this.pausePending) return;
      this.pausePending = true;
      try {
        const method = this.isPaused ? 'resume' : 'pause';
        await fetch(`/api/v1/queue/default/${method}`, { method: 'PUT' });
        this.isPaused = !this.isPaused;
      } catch (e) {
        this._setError('Could not toggle pause.');
      } finally {
        this.pausePending = false;
      }
    },

    async cancelQueueItem(itemId) {
      if (this.itemBusy[`cancel:${itemId}`]) return;
      this.itemBusy[`cancel:${itemId}`] = true;
      try {
        await fetch(`/api/v1/queue/default/i/${itemId}`, { method: 'DELETE' });
        await this.loadQueuePage({ mode: 'reset' });
      } catch (e) { this._setError('Could not cancel item.'); } finally {
        this.itemBusy[`cancel:${itemId}`] = false;
      }
    },

    async moveToFront(itemId) {
      if (this.itemBusy[`move_front:${itemId}`]) return;
      this.itemBusy[`move_front:${itemId}`] = true;
      try {
        const resp = await fetch(`/api/v1/queue/default/i/${itemId}/move_front`, { method: 'PUT' });
        if (!resp.ok) throw new Error(await resp.text());
        await this.loadQueuePage({ mode: 'reset' });
      } catch (e) { this._setError(`Could not move item to front: ${e.message}`); } finally {
        this.itemBusy[`move_front:${itemId}`] = false;
      }
    },

    async resubmitItem(itemId) {
      if (this.itemBusy[`resubmit:${itemId}`]) return;
      this.itemBusy[`resubmit:${itemId}`] = true;
      try {
        const resp = await fetch(`/api/v1/queue/default/i/${itemId}/resubmit`, { method: 'POST' });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();
        this.queueItems.push(data.item_id);
        this.isGenerating = true;
        this._pollItem(data.item_id);
        await this.loadQueuePage({ mode: 'reset' });
      } catch (e) { this._setError(`Could not resubmit: ${e.message}`); } finally {
        this.itemBusy[`resubmit:${itemId}`] = false;
      }
    },

    async pruneQueue() {
      if (this.prunePending) return;
      this.prunePending = true;
      try {
        await fetch('/api/v1/queue/default/prune', { method: 'PUT' });
        await this.loadQueuePage({ mode: 'reset' });
      } catch (e) { this._setError('Could not prune queue.'); } finally {
        this.prunePending = false;
      }
    },

    async loadWorkerStatus() {
      try {
        const resp = await fetch('/api/v1/queue/default/status');
        if (!resp.ok) return;
        const data = await resp.json();
        this.isPaused = data.paused;
        this.maxBatchSize = data.max_batch_size;
        this.editBatchVal = this.maxBatchSize;
        this.probeBatchSize = data.probe_batch_size ?? 0;
        this.vaeSlicing = data.vae_slicing ?? false;
        this.vramUsed = data.vram_used ?? 0;
        this.vramTotal = data.vram_total ?? 0;
        this.imagesPerSec = data.images_per_sec ?? 0;
        this.runtimeMode = data.mode ?? 'local';
        this.thinClient = Boolean(data.thin_client);
        if (data.render_status) {
          this._applyRenderStatus(data.render_status);
        }
        if (this.thinClient && this.activeTab === 'ti') {
          this.activeTab = 'generate';
        }
      } catch (e) {}
    },

    _applyRenderStatus(data) {
      if (!data || !data.stage || data.stage === 'idle') {
        this.renderStatus = null;
        if (Array.isArray(this.poolStatus.backends)) {
          this.poolStatus.backends = this.poolStatus.backends.map(b =>
            b.activity ? { ...b, activity: null } : b
          );
        }
        return;
      }
      this.renderStatus = data;
      if (data.backend_id && Array.isArray(this.poolStatus.backends)) {
        this.poolStatus.backends = this.poolStatus.backends.map(b =>
          b.id === data.backend_id ? { ...b, activity: data } : b
        );
      }
    },

    isRenderStatusActive() {
      const st = this.renderStatus;
      return Boolean(st && st.stage && st.stage !== 'idle');
    },

    isPrepStatusActive() {
      const st = this.renderStatus;
      return Boolean(st && st.stage && st.stage !== 'idle' && st.stage !== 'rendering');
    },

    activeProgressValue() {
      const p = this.renderStatus?.progress;
      if (this.isRenderStatusActive() && typeof p === 'number' && Number.isFinite(p) && p > 0) {
        return p;
      }
      if (this.isPrepStatusActive()) {
        return 0;
      }
      return this.previewProgress;
    },

    formatBytes(bytes) {
      if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '';
      if (bytes < 1024) return `${Math.round(bytes)} B`;
      const units = ['KB', 'MB', 'GB', 'TB'];
      let val = bytes / 1024;
      let idx = 0;
      while (val >= 1024 && idx < units.length - 1) {
        val /= 1024;
        idx += 1;
      }
      return `${val >= 100 ? val.toFixed(0) : val >= 10 ? val.toFixed(1) : val.toFixed(2)} ${units[idx]}`;
    },

    formatRate(bps) {
      if (bps == null || !Number.isFinite(bps) || bps <= 0) return '';
      return `${this.formatBytes(bps)}/s`;
    },

    formatEta(seconds) {
      if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '';
      const s = Math.ceil(seconds);
      if (s <= 0) return 'almost done';
      if (s < 60) return `~${s}s left`;
      const mins = Math.floor(s / 60);
      const remS = s % 60;
      if (mins < 60) return `~${mins}m ${String(remS).padStart(2, '0')}s left`;
      const hrs = Math.floor(mins / 60);
      const remM = mins % 60;
      return `~${hrs}h ${String(remM).padStart(2, '0')}m left`;
    },

    renderStatusIcon(st) {
      switch (st?.stage) {
        case 'uploading_assets':  return '⬆';
        case 'downloading_model': return '⬇';
        case 'loading_model':     return '⚙';
        case 'loading_loras':     return '🧩';
        case 'encoding_prompts':  return '📝';
        case 'preparing_sidecar': return '∅';
        case 'checking_assets':
        case 'hashing_assets':    return '🔍';
        case 'rendering':         return '🎨';
        default:                  return '⏳';
      }
    },

    renderStatusHeadline(st) {
      if (!st) return '';
      const base = st.message || st.stage || '';
      if (st.backend_name && !base.includes(st.backend_name)) {
        return `${base} (${st.backend_name})`;
      }
      return base;
    },

    renderStatusMetrics(st) {
      if (!st) return '';
      const parts = [];
      if (typeof st.progress === 'number' && Number.isFinite(st.progress)) {
        parts.push(`${Math.round(st.progress * 100)}%`);
      }
      if (st.bytes_total > 0) {
        parts.push(`${this.formatBytes(st.bytes_done || 0)} / ${this.formatBytes(st.bytes_total)}`);
      }
      if (st.items_total > 0) {
        let unit = '';
        if (st.stage === 'uploading_assets' || st.stage === 'downloading_model') {
          unit = st.items_total === 1 ? 'file' : 'files';
        } else if (st.stage === 'rendering') {
          unit = st.items_total === 1 ? 'step' : 'steps';
        }
        const count = `${st.items_done ?? 0}/${st.items_total}`;
        parts.push(unit ? `${count} ${unit}` : count);
      }
      if (st.rate_bps > 0) {
        parts.push(this.formatRate(st.rate_bps));
      }
      return parts.join(' · ');
    },

    formatBackendGpu(gpu) {
      if (!gpu || !(gpu.total_vram_bytes > 0)) return '';
      const freeGb = ((gpu.free_vram_bytes ?? 0) / 1e9).toFixed(1);
      const totalGb = (gpu.total_vram_bytes / 1e9).toFixed(1);
      return `${gpu.gpu_name || 'GPU'}: ${freeGb} / ${totalGb} GB free`;
    },

    _applyPoolStatus(data) {
      if (!data) return;
      this.poolStatus = {
        all_unavailable: Boolean(data.all_unavailable),
        retry_in_s: Number(data.retry_in_s || 0),
        enabled_count: Number(data.enabled_count || 0),
        total_count: Number(data.total_count || 0),
        active_backend_id: data.active_backend_id || null,
        backends: Array.isArray(data.backends) ? data.backends : [],
      };
      clearInterval(this._poolCountdownTimer);
      this._poolCountdownTimer = null;
      this.poolRetryCountdown = Math.ceil(this.poolStatus.retry_in_s || 0);
      if (this.poolStatus.all_unavailable && this.poolRetryCountdown > 0) {
        this._poolCountdownTimer = setInterval(() => {
          if (this.poolRetryCountdown > 0) {
            this.poolRetryCountdown -= 1;
          } else {
            clearInterval(this._poolCountdownTimer);
            this._poolCountdownTimer = null;
          }
        }, 1000);
      }
    },

    async loadRenderBackends() {
      try {
        const resp = await fetch('/api/v1/render-backends/');
        if (!resp.ok) return;
        this._applyPoolStatus(await resp.json());
      } catch (e) {}
    },

    async addRenderBackend() {
      const name = (this.newBackend.name || '').trim();
      const url = (this.newBackend.url || '').trim();
      if (!name || !url) return;
      try {
        const resp = await fetch('/api/v1/render-backends/', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name,
            url,
            token: this.newBackend.token || '',
            enabled: Boolean(this.newBackend.enabled),
          }),
        });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({}));
          this._setError(err.detail || 'Failed to add remote GPU backend.');
          return;
        }
        this.newBackend = { name: '', url: 'http://127.0.0.1:8766', token: '', enabled: true };
        await this.loadRenderBackends();
      } catch (e) {
        this._setError('Failed to add remote GPU backend.');
      }
    },

    async toggleRenderBackend(backend) {
      try {
        const resp = await fetch(`/api/v1/render-backends/${backend.id}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled: !backend.enabled }),
        });
        if (resp.ok) await this.loadRenderBackends();
      } catch (e) {
        this._setError('Failed to toggle remote GPU backend.');
      }
    },

    async probeRenderBackend(id) {
      try {
        await fetch(`/api/v1/render-backends/${id}/probe`, { method: 'POST' });
        await this.loadRenderBackends();
      } catch (e) {
        this._setError('Failed to probe remote GPU backend.');
      }
    },

    async unloadRenderBackend(id) {
      try {
        await fetch(`/api/v1/render-backends/${id}/unload`, { method: 'POST' });
        await this.loadRenderBackends();
      } catch (e) {
        this._setError('Failed to unload model on remote GPU backend.');
      }
    },

    async deleteRenderBackend(id) {
      try {
        await fetch(`/api/v1/render-backends/${id}`, { method: 'DELETE' });
        await this.loadRenderBackends();
      } catch (e) {
        this._setError('Failed to delete remote GPU backend.');
      }
    },

    async retryRenderBackendsNow() {
      try {
        const resp = await fetch('/api/v1/render-backends/retry_now', { method: 'POST' });
        if (resp.ok) this._applyPoolStatus(await resp.json());
      } catch (e) {
        this._setError('Failed to trigger backend pool retry.');
      }
    },

    async submitBatchSize() {
      this.editingBatchSize = false;
      const val = Math.max(0, parseInt(this.editBatchVal) || 0);
      if (val === this.maxBatchSize) return;
      this.maxBatchSize = val;  // optimistic update
      try {
        const resp = await fetch('/api/v1/queue/default/max_batch_size', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ max_batch_size: val }),
        });
        if (resp.ok) {
          const data = await resp.json();
          this.maxBatchSize = data.max_batch_size;
          this.editBatchVal = this.maxBatchSize;
        }
      } catch (e) {
        this._setError('Could not set max batch size.');
        this.loadWorkerStatus();  // revert to server truth
      }
    },

    async setMaxBatchSize(n) {
      const val = Math.max(0, parseInt(n) || 0);
      try {
        await fetch('/api/v1/queue/default/max_batch_size', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ max_batch_size: val }),
        });
        this.maxBatchSize = val;
      } catch (e) { this._setError('Could not set max batch size.'); }
    },

    async setVaeSlicing(enabled) {
      this.vaeSlicing = !!enabled;       // optimistic update
      this.vaeSlicingPending = true;
      try {
        const resp = await fetch('/api/v1/queue/default/vae_slicing', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ vae_slicing: this.vaeSlicing }),
        });
        if (!resp.ok) throw new Error(await resp.text());
      } catch (e) {
        this._setError(`Could not update VAE slicing: ${e.message}`);
        this.loadWorkerStatus();  // revert to server truth
      } finally {
        this.vaeSlicingPending = false;
      }
    },

    // Serialise the current filters to a query string. mode:
    //   'reset'     -> offset 0
    //   'append'    -> offset = queueDetails.length (next page)
    //   'reconcile' -> offset 0
    buildQueueQuery({ mode }) {
      const f = this._queueFilters;
      const params = new URLSearchParams();
      let statuses = [];
      if (f.state === 'active') statuses = ['pending', 'processing'];
      else if (f.state === 'done') statuses = ['completed', 'failed', 'cancelled'];
      for (const s of f.status) {
        if (!statuses.includes(s)) statuses.push(s);
      }
      if (statuses.length > 0) params.set('status', statuses.join(','));
      if (f.model) params.set('model', f.model);
      const q = (f.q || '').trim();
      if (q) params.set('q', q);
      params.set('offset', mode === 'append' ? String(this.queueDetails.length) : '0');
      params.set('limit', '100');
      return params.toString();
    },

    async loadQueuePage({ mode }) {
      if (this._queueLoading) return;
      this._queueLoading = true;
      try {
        const resp = await fetch(`/api/v1/queue/default/?${this.buildQueueQuery({ mode })}`);
        if (!resp.ok) return;
        const data = await resp.json();
        const incoming = data.items || [];

        if (mode === 'reset') {
          this.queueDetails = incoming;
          this._queuePage = 0;
        } else if (mode === 'append') {
          this._queuePage += 1;
          const seen = new Set(this.queueDetails.map(i => i.item_id));
          const fresh = incoming.filter(i => !seen.has(i.item_id));
          this.queueDetails = [...this.queueDetails, ...fresh];
        } else { // 'reconcile' — merge page 0 in place, preserve scroll position
          const byId = new Map(incoming.map(i => [i.item_id, i]));
          for (const row of this.queueDetails) {
            const fresh = byId.get(row.item_id);
            if (fresh) {
              row.status = fresh.status;
              row.error = fresh.error;
              row.output_image_name = fresh.output_image_name;
            }
          }
          const known = new Set(this.queueDetails.map(i => i.item_id));
          const brandNew = incoming.filter(i => !known.has(i.item_id));
          if (brandNew.length) this.queueDetails = [...this.queueDetails, ...brandNew];
        }

        this.queueTotal = data.total ?? this.queueDetails.length;
        this.queuePriorityCount = data.priority_count ?? 0;
        this.queueHasMore = !!data.has_more;
        this.queueSummary = data.summary || this.queueSummary;
        this.queueModels = data.models || [];
      } catch (e) {
        // Leave state as-is on failure; the next poll / action will retry.
      } finally {
        this._queueLoading = false;
      }
    },

    onQueueScroll() {
      const el = this.$refs.queueBody;
      if (!el) return;
      if (el.scrollHeight - el.scrollTop - el.clientHeight < 300
          && this.queueHasMore && !this._queueLoading) {
        this.loadQueuePage({ mode: 'append' });
      }
    },

    updateQueueFilters() {
      this._queueFilters.q = this.queueSearchDraft.trim();
      this.loadQueuePage({ mode: 'reset' });
    },

    resetQueueFilters() {
      this.queueSearchDraft = '';
      this._queueFilters = { state: 'all', status: [], model: '', q: '' };
      this.loadQueuePage({ mode: 'reset' });
    },

    setQueueState(state) {
      this._queueFilters.state = state;
      this._queueFilters.status =
        state === 'active' ? ['pending', 'processing']
        : state === 'done' ? ['completed', 'failed', 'cancelled']
        : [];
      this.loadQueuePage({ mode: 'reset' });
    },

    // Show the "Prepend" divider at the bottom of the last high-rank
    // (priority_value > 1) row — only when rank-1 rows follow it.
    isLastPriorityRow(idx) {
      return idx === this.queuePriorityCount - 1 && idx < this.queueDetails.length - 1;
    },

    // Client-side copy of the backend filter — used by the queue_item_enqueued
    // WS handler to decide whether a brand-new item should be appended live.
    rowMatchesFilters(item) {
      const f = this._queueFilters;
      let statuses = [];
      if (f.state === 'active') statuses = ['pending', 'processing'];
      else if (f.state === 'done') statuses = ['completed', 'failed', 'cancelled'];
      for (const s of f.status) {
        if (!statuses.includes(s)) statuses.push(s);
      }
      if (statuses.length > 0 && !statuses.includes(item.status)) return false;
      if (f.model && item.model_key !== f.model) return false;
      const q = (f.q || '').trim().toLowerCase();
      if (q && !(item.prompt || '').toLowerCase().includes(q)) return false;
      return true;
    },

    timeAgo(iso) {
      if (!iso) return '';
      // Backend timestamps are naive UTC — parse them as UTC.
      const t = new Date(/[zZ]|[+-]\d\d:\d\d$/.test(iso) ? iso : iso + 'Z');
      if (isNaN(t.getTime())) return '';
      const s = Math.floor((Date.now() - t.getTime()) / 1000);
      if (s < 60) return 'just now';
      if (s < 3600) return `${Math.floor(s / 60)}m ago`;
      if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
      return t.toLocaleDateString();
    },

    async loadQueueDetails() {
      await this.loadQueuePage({ mode: 'reset' });
      // Keep loaded-model indicator and VRAM in sync while on the queue tab.
      await this.checkLoadedModel();
      await this.loadWorkerStatus();
    },

    async cancelQueueItem(itemId) {
      try {
        await fetch(`/api/v1/queue/default/i/${itemId}`, { method: 'DELETE' });
        await this.loadQueuePage({ mode: 'reset' });
      } catch (e) { this._setError('Could not cancel item.'); }
    },

    async moveToFront(itemId) {
      try {
        const resp = await fetch(`/api/v1/queue/default/i/${itemId}/move_front`, { method: 'PUT' });
        if (!resp.ok) throw new Error(await resp.text());
        await this.loadQueuePage({ mode: 'reset' });
      } catch (e) { this._setError(`Could not move item to front: ${e.message}`); }
    },

    async resubmitItem(itemId) {
      try {
        const resp = await fetch(`/api/v1/queue/default/i/${itemId}/resubmit`, { method: 'POST' });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();
        this.queueItems.push(data.item_id);
        this.isGenerating = true;
        this._pollItem(data.item_id); // safety-net timeout only
        await this.loadQueuePage({ mode: 'reset' });
      } catch (e) { this._setError(`Could not resubmit: ${e.message}`); }
    },

    async pruneQueue() {
      try {
        await fetch('/api/v1/queue/default/prune', { method: 'PUT' });
        await this.loadQueuePage({ mode: 'reset' });
        this.queueItems = this.queueItems.filter(id =>
          this.queueDetails.some(d => d.item_id === id && (d.status === 'pending' || d.status === 'processing'))
        );
      } catch (e) { this._setError('Could not prune queue.'); }
    },

    viewQueueImage(imageName) {
      this.activeTab = 'generate';
      this.$nextTick(() => {
        this.selectImageFromEvent({ detail: { imageName } });
        window.dispatchEvent(new CustomEvent('select-image', { detail: { imageName } }));
      });
    },

    // ---- Model cache management ----

    async checkLoadedModel() {
      try {
        const resp = await fetch('/api/v2/models/loaded');
        if (resp.ok) {
          const data = await resp.json();
          this.loadedModelKey = data.loaded_key ?? null;
        }
      } catch (e) {
        console.error("failed to load model:", e)
      }
    },

    async clearModelCache() {
      if (this.clearingCache || (this.isGenerating && !this.isPaused)) return;
      this.clearingCache = true;
      try {
        const resp = await fetch('/api/v2/models/unload_cache', { method: 'POST' });
        if (resp.ok) {
          this.loadedModelKey = null;
        } else {
          const err = await resp.json().catch(() => ({}));
          this._setError(`Could not unload model: ${err.detail || resp.statusText}`);
        }
      } catch (e) {
        this._setError(`Could not unload model: ${e.message}`);
      } finally {
        this.clearingCache = false;
      }
    },

    // ----------------------------------------------------------------
    // Models
    // ----------------------------------------------------------------

    async loadBases() {
      try {
        const resp = await fetch('/api/v2/models/bases');
        if (!resp.ok) return;
        const data = await resp.json();
        setBaseSpecs(data.bases || []);
        this.availableBases = getBaseSpecs();
      } catch (e) {}
    },

    async loadModels() {
      try {
        const resp = await fetch('/api/v2/models/');
        if (!resp.ok) return;
        const data = await resp.json();
        this.models = data.models || [];
        if (this.models.length > 0 && !this.modelKey) this.selectModel(this.models[0].key);
        // Advisory panel state for the Models tab; never blocks the list.
        this.loadNullEmbeds();
      } catch (e) {}
    },

    // ----------------------------------------------------------------
    // SANA trained CFG null (y_embedding) provisioning — diffusers-ui-0p6
    // ----------------------------------------------------------------

    async loadNullEmbeds() {
      try {
        const resp = await fetch('/api/v2/models/sana-null-embed');
        if (!resp.ok) return;
        this.nullEmbeds = await resp.json();
      } catch (e) {
        /* status only — a failure just hides the panel */
      }
    },

    nullEmbedFor(modelKey) {
      return (this.nullEmbeds.items || []).find(i => i.model_key === modelKey) || null;
    },

    nullEmbedRunning() {
      return (this.nullEmbeds.items || []).some(i => i.job?.state === 'running');
    },

    // What clicking Fetch will cost, from the probe the server already ran.
    nullEmbedHint(item) {
      if (!item) return '';
      if (item.job?.state === 'error') return '';
      if (item.probe?.cached_pth) {
        const name = item.probe.cached_pth.split('/').pop();
        return `from the cached ${name} — no download`;
      }
      if ((item.probe?.repos || []).length) return 'by range-reading the raw .pth (~3 MB)';
      return 'from a local .pth or an existing sidecar';
    },

    nullEmbedReadyLine(item) {
      const p = item?.probe?.provenance || {};
      const size = item?.probe?.size_bytes
        ? ` · ${(item.probe.size_bytes / 1048576).toFixed(1)} MB` : '';
      const shape = p.shape ? ` · ${p.shape.join('×')}` : '';
      return `${p.method || 'installed'}${shape}${size}`;
    },

    // The sidecar is attached at load time, so a model already in VRAM keeps the
    // empty-string null until the next generation reloads it.
    nullEmbedNeedsReload(item) {
      return !!(item?.loaded && item.job?.state === 'done'
                && item.job?.result?.method && item.job.result.method !== 'already-present');
    },

    // Sidecars that can be cloned for this model (merges / composed entries),
    // excluding its own name.
    nullEmbedCopies(modelKey) {
      const own = this.nullEmbedFor(modelKey)?.probe?.stem;
      return (this.nullEmbeds.sidecars || []).filter(s => s.stem !== own);
    },

    async fetchNullEmbed(item, { copyFrom = '', allowDownload = false } = {}) {
      if (!item) return;
      try {
        const resp = await fetch('/api/v2/models/sana-null-embed', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model_key: item.model_key,
            ...(copyFrom ? { copy_from: copyFrom } : {}),
            ...(allowDownload ? { allow_download: true } : {}),
          }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          const detail = data?.detail;
          throw new Error(typeof detail === 'string' ? detail
                          : (detail?.message || `HTTP ${resp.status}`));
        }
        item.job = data.job;          // optimistic: the row shows progress now
        this._startNullEmbedPolling();
      } catch (e) {
        this._setError(`Could not fetch the CFG null: ${e.message}`);
      }
    },

    _startNullEmbedPolling() {
      if (this._nullEmbedTimer) return;
      this._nullEmbedTimer = setInterval(async () => {
        await this.loadNullEmbeds();
        if (!this.nullEmbedRunning()) this._stopNullEmbedPolling();
      }, 1500);
    },

    _stopNullEmbedPolling() {
      clearInterval(this._nullEmbedTimer);
      this._nullEmbedTimer = null;
    },

    async scanHfCache() {
      this.discoverOpen = true;   // results render inside the section
      try {
        const data = await (await fetch('/api/v2/models/scan_hf_cache')).json();
        this.candidates = (data.candidates || []).map(c => ({
          ...c,
          cfg_locked: typeof c.cfg_locked === 'boolean'
            ? c.cfg_locked
            : defaultCfgLockedForName(c.name, c.source, c.base),
        }));
        this.scanDone = true;
      } catch (e) { this._setError(`Scan failed: ${e.message}`); }
    },

    async scanLocalDir() {
      if (!this.localScanPath) return;
      this.discoverOpen = true;   // results render inside the section
      try {
        const data = await (await fetch(`/api/v2/models/scan_local_dir?path=${encodeURIComponent(this.localScanPath)}`)).json();
        this.candidates = (data.candidates || []).map(c => ({
          ...c,
          cfg_locked: typeof c.cfg_locked === 'boolean'
            ? c.cfg_locked
            : defaultCfgLockedForName(c.name, c.source, c.base),
        }));
        this.scanDone = true;
      } catch (e) { this._setError(`Scan failed: ${e.message}`); }
    },

    isInstalled(candidate) {
      if (candidate.kind === 'lora') {
        return this.loraEntries.some(l => l.path === candidate.key || l.path === candidate.source);
      }
      return this.models.some(m => m.source === candidate.source);
    },

    async registerCandidate(candidate) {
      try {
        // A candidate whose weights are already quantized on disk
        // (diffusers-ui-qt8) has no quantization to request — sending one would
        // be refused by the API anyway.
        const quant = candidate.precision_locked ? null : (candidate.quantization || null);
        const body = {
          name: candidate.name,
          base: candidate.base,
          source_type: candidate.source_type,
          cfg_locked: !!candidate.cfg_locked,
          ...(quant ? { quantization: quant } : {}),
        };
        const resp = await fetch(`/api/v2/models/install?${new URLSearchParams({ source: candidate.source })}`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (!resp.ok) throw new Error(await resp.text());
        await this.loadModels();
      } catch (e) { this._setError(`Register failed: ${e.message}`); }
    },

    async installLoraCandidate(candidate) {
      try {
        const body = { source: candidate.source, name: candidate.name };
        if (candidate.base) body.base = candidate.base;
        const resp = await fetch('/api/v1/loras/install', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (!resp.ok) throw new Error(await resp.text());
        await this.fetchLoras();
      } catch (e) { this._setError(`Install LoRA failed: ${e.message}`); }
    },

    // Extract "owner/repo" from a bare id or full HF URL.
    _normaliseHfRepoId(raw) {
      const s = raw.trim();
      // https://huggingface.co/owner/repo  or  hf.co/owner/repo
      const m = s.match(/(?:huggingface\.co|hf\.co)\/([^/]+\/[^/?#]+)/);
      if (m) return m[1].replace(/\/$/, '');
      return s;   // assume it's already "owner/repo"
    },

    // Mirror the backend scanner heuristic (driven by the /bases spec list).
    _guessBaseFromId(id) {
      return guessBaseFromId(id);
    },

    // Called whenever the repoId input changes — keeps name, base, and default CFG lock in sync.
    onHfRepoIdInput() {
      const id = this._normaliseHfRepoId(this.hfInstall.repoId);
      const short = id.split('/').pop() || '';
      if (!this.hfInstall.name || this.hfInstall._nameAutoFilled) {
        this.hfInstall.name = short;
        this.hfInstall._nameAutoFilled = true;
      }
      this.hfInstall.base = this._guessBaseFromId(id);
      if (!this.hfInstall._cfgLockedManual) {
        this.hfInstall.cfgLocked = defaultCfgLockedForName(this.hfInstall.name, id,
                                   this.hfInstall.base);
      }
    },

    onHfNameInput() {
      this.hfInstall._nameAutoFilled = false;
      if (!this.hfInstall._cfgLockedManual) {
        this.hfInstall.cfgLocked = defaultCfgLockedForName(this.hfInstall.name,
                                   this.hfInstall.repoId, this.hfInstall.base);
      }
    },

    // Picking a base explicitly is a stronger signal than the name/repo
    // auto-fill: re-derive the CFG-lock default from the base's variant rows
    // (distilled Klein -4b/-9b lock to 1, turbo rows to 0) and drop a stale
    // manual override for the previous base (diffusers-ui-2xi.6).
    onHfBaseChange() {
      this.hfInstall._cfgLockedManual = false;
      this.hfInstall.cfgLocked = defaultCfgLockedForName(
        this.hfInstall.name, this.hfInstall.repoId, this.hfInstall.base);
    },

    // Install-card notice for the selected base (license / remote-code warnings),
    // served by GET /api/v2/models/bases — no hardcoded per-base HTML.
    installBaseHint() {
      return baseSpec(this.hfInstall.base)?.install_hint || '';
    },

    async installFromHf() {
      const repoId = this._normaliseHfRepoId(this.hfInstall.repoId);
      if (!repoId || !repoId.includes('/')) {
        this._setError('Enter a valid HuggingFace repo ID (owner/repo) or URL.');
        return;
      }
      const name = this.hfInstall.name.trim() || repoId.split('/').pop();
      this.hfInstall.pending = true;
      try {
        const body = {
          name,
          base: this.hfInstall.base,
          source_type: 'hf_repo_id',
          ...(this.hfInstall.apiKey.trim()    ? { hf_api_key:    this.hfInstall.apiKey.trim() }    : {}),
          ...(this.hfInstall.quantization     ? { quantization:  this.hfInstall.quantization }      : {}),
          vae_tiling: this.hfInstall.vaeTiling,
          use_compel: this.hfInstall.useCompel,
          cfg_locked: !!this.hfInstall.cfgLocked,
        };
        const resp = await fetch(`/api/v2/models/install?${new URLSearchParams({ source: repoId })}`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        if (!resp.ok) throw new Error(await resp.text());
        await this.loadModels();
        // Reset form on success
        this.hfInstall = { repoId: '', name: '', base: 'sd-1', apiKey: '', quantization: '', vaeTiling: false, useCompel: true, cfgLocked: false, _cfgLockedManual: false, pending: false };
      } catch (e) {
        this._setError(`Install failed: ${e.message}`);
      } finally {
        this.hfInstall.pending = false;
      }
    },

    async deleteModel(key) {
      if (!confirm('Delete this model?')) return;
      try {
        await fetch(`/api/v2/models/${key}`, { method: 'DELETE' });
        await this.loadModels();
        if (this.modelKey === key) this.selectModel(this.models[0]?.key || '');
      } catch (e) { this._setError('Could not delete model.'); }
    },

    startEdit(m) {
      this.modelEditingKey = m.key;
      this.modelEditName = m.name;
      this.$nextTick(() => {
        document.getElementById(`name-input-${m.key}`)?.focus();
      });
    },

    async commitRename(key) {
      const name = this.modelEditName.trim();
      this.modelEditingKey = null;
      if (!name) return;
      const current = this.models.find(m => m.key === key);
      if (current && current.name === name) return;
      try {
        const resp = await fetch(`/api/v2/models/${key}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        await this.loadModels();
      } catch (e) { this._setError(`Rename failed: ${e.message}`); }
    },

    async setModelQuantization(key, quantization) {
      try {
        const resp = await fetch(`/api/v2/models/${key}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          // Send empty string to explicitly clear quantization
          body: JSON.stringify({ quantization: quantization || '' }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        await this.loadModels();
      } catch (e) { this._setError(`Could not update quantization: ${e.message}`); }
    },

    async setModelVaeTiling(key, enabled) {
      this.vaeTilingPendingKey = key;
      try {
        const resp = await fetch(`/api/v2/models/${key}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ vae_tiling: !!enabled }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        await this.loadModels();
      } catch (e) { this._setError(`Could not update VAE tiling: ${e.message}`); }
      finally { this.vaeTilingPendingKey = null; }
    },

    async setModelUseCompel(key, enabled) {
      this.useCompelPendingKey = key;
      try {
        const resp = await fetch(`/api/v2/models/${key}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ use_compel: !!enabled }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        await this.loadModels();
      } catch (e) { this._setError(`Could not update Compel: ${e.message}`); }
      finally { this.useCompelPendingKey = null; }
    },

    async setModelCfgLocked(key, locked) {
      this.cfgLockedPendingKey = key;
      try {
        const resp = await fetch(`/api/v2/models/${key}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ cfg_locked: !!locked }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        await this.loadModels();
        this._coerceCfgToModel();
      } catch (e) { this._setError(`Could not update CFG lock: ${e.message}`); }
      finally { this.cfgLockedPendingKey = null; }
    },

    async openAliasEditor(m) {
      if (!m) return;
      if ((this.poolStatus.backends || []).length === 0) {
        await this.loadRenderBackends();
      }
      const remoteSources = {};
      for (const b of (this.poolStatus.backends || [])) {
        const existing = (m.remote_sources || {})[b.id];
        remoteSources[b.id] = {
          source: existing?.source || '',
          source_type: existing?.source_type || 'auto',
        };
      }
      for (const [bid, val] of Object.entries(m.remote_sources || {})) {
        if (!remoteSources[bid]) {
          remoteSources[bid] = {
            source: val?.source || '',
            source_type: val?.source_type || 'auto',
          };
        }
      }
      this.aliasEditForm = {
        aliasesText: (m.aliases || []).join(', '),
        hfId: m.hf_id || '',
        remoteSources,
        pending: false,
        error: '',
      };
      this.aliasEditKey = m.key;
    },

    closeAliasEditor() {
      this.aliasEditKey = null;
      this.aliasEditForm = { aliasesText: '', hfId: '', remoteSources: {}, pending: false, error: '' };
    },

    aliasRemoteBackends() {
      const seen = new Set();
      const rows = [];
      for (const b of (this.poolStatus.backends || [])) {
        seen.add(b.id);
        rows.push({ id: b.id, name: b.name });
      }
      for (const bid of Object.keys(this.aliasEditForm.remoteSources || {})) {
        if (!seen.has(bid)) {
          rows.push({ id: bid, name: bid });
        }
      }
      return rows;
    },

    async saveModelAliases(key) {
      this.aliasEditForm.pending = true;
      this.aliasEditForm.error = '';
      try {
        const aliases = (this.aliasEditForm.aliasesText || '')
          .split(/[,\n]/)
          .map(s => s.trim())
          .filter(Boolean);
        const hfId = (this.aliasEditForm.hfId || '').trim();
        const remoteSources = {};
        for (const [bid, entry] of Object.entries(this.aliasEditForm.remoteSources || {})) {
          const src = (entry?.source || '').trim();
          if (!src) continue;
          const payload = { source: src };
          if (entry.source_type === 'local_path' || entry.source_type === 'hf_repo_id') {
            payload.source_type = entry.source_type;
          }
          remoteSources[bid] = payload;
        }
        const resp = await fetch(`/api/v2/models/${key}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            aliases,
            hf_id: hfId,
            remote_sources: remoteSources,
          }),
        });
        if (!resp.ok) {
          const data = await resp.json().catch(() => ({}));
          this.aliasEditForm.error = data.detail || `Failed to save aliases (HTTP ${resp.status})`;
          return;
        }
        await this.loadModels();
        this.closeAliasEditor();
      } catch (e) {
        this.aliasEditForm.error = e.message || 'Could not save aliases.';
      } finally {
        this.aliasEditForm.pending = false;
      }
    },

    remoteOverridesForBackend(backendId) {
      const out = [];
      for (const m of (this.models || [])) {
        const ov = (m.remote_sources || {})[backendId];
        if (ov && ov.source) {
          out.push({ key: m.key, name: m.name, source: ov.source, source_type: ov.source_type });
        }
      }
      return out;
    },

    jumpToModelAliases(modelKey) {
      const m = this.models.find(mm => mm.key === modelKey);
      this.activeTab = 'models';
      if (m) this.openAliasEditor(m);
    },

    toggleMerge() {
      if (this.mergeOpen) { this.mergeOpen = false; return; }
      // Rebuild fresh on every open (same behaviour as the old modal): the SANA
      // list may have changed; selections/weights are cheap to redo.
      this.mergeForm = {
        name: '',
        error: '',
        pending: false,
        components: this.sanaBaseModels().map(m => ({ key: m.key, name: m.name, selected: false, weight: 1.0, warning: null })),
      };
      this.mergeOpen = true;
    },

    clearMergeWarnings() {
      for (const c of this.mergeForm.components) c.warning = null;
      this.mergeForm.error = '';
    },

    async addMerge() {
      const form = this.mergeForm;
      const sel = form.components.filter(c => c.selected);
      if (!form.name.trim() || sel.length < 2) {
        form.error = 'Merge needs a name and at least 2 SANA models.';
        return;
      }
      // Clear stale warnings before re-checking
      this.clearMergeWarnings();
      form.pending = true;
      try {
        const resp = await fetch('/api/v2/models/merge', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: form.name.trim(),
            components: sel.map(c => ({ key: c.key, weight: Number(c.weight) || 1.0 })),
          }),
        });
        if (!resp.ok) {
          const err = await resp.json().catch(() => null);
          const detail = err && err.detail;
          // Architecture mismatch → red warning on offending rows, panel stays open
          if (detail && typeof detail === 'object' && detail.components) {
            for (const c of form.components) {
              c.warning = detail.components[c.key] || null;
            }
            return;   // finally still resets pending; user can correct or collapse
          }
          throw new Error(typeof detail === 'string' ? detail : 'Could not create merge');
        }
        this.mergeOpen = false;
        await this.loadModels();
      } catch (e) {
        this._setError(`Merge failed: ${e.message}`);
      } finally {
        form.pending = false;
      }
    },

    // ----------------------------------------------------------------
    // Composed models (base SANA + trained transformer override)
    // expandable section in the Models tab
    // ----------------------------------------------------------------

    sanaBaseModels() {
      // Plain SANA entries — the candidate list for both the Add-Composed base
      // radios and the Add-Merge component rows (a merge can't merge itself).
      return this.models.filter(m => m.base === 'sana' && !m.merge);
    },

    toggleCompose() {
      this.composeOpen = !this.composeOpen;
      const bases = this.sanaBaseModels();
      if (this.composeOpen && !this.composeForm.baseKey && bases.length === 1) {
        this.composeForm.baseKey = bases[0].key;   // sole candidate → preselect
      }
    },

    async scanTransformers() {
      const form = this.composeForm;
      const dir = this.composeScanDir.trim();
      if (!dir) { form.error = 'Enter a directory to search first.'; return; }
      form.error = '';
      form.scanPending = true;
      try {
        const resp = await fetch(`/api/v2/models/safetensors?${new URLSearchParams({ path: dir })}`);
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) {
          throw new Error(typeof data?.detail === 'string' ? data.detail : `HTTP ${resp.status}`);
        }
        form.scanFiles = data.files || [];
        form.scanDone = true;
        if (data.truncated) {
          form.error = `More than ${form.scanFiles.length} files below ${dir} — showing the newest ones only.`;
        }
      } catch (e) {
        form.error = `Scan failed: ${e.message}`;
        form.scanFiles = [];
        form.scanDone = true;
      } finally {
        form.scanPending = false;
      }
    },

    pickTransformer(f) {
      this.composeForm.transformerPath = f.path;
      this.composeForm.error = '';
    },

    _fmtBytes(bytes) {
      if (!Number.isFinite(bytes)) return '';
      const gb = bytes / 2 ** 30;
      if (gb >= 1) return `${gb.toFixed(1)} GB`;
      return `${Math.max(1, Math.round(bytes / 2 ** 20))} MB`;
    },

    async addOverride() {
      const form = this.composeForm;
      if (!form.name.trim() || !form.baseKey || !form.transformerPath.trim()) {
        form.error = 'A composed model needs a name, a base model and a trained transformer file.';
        return;
      }
      form.error = '';
      form.pending = true;
      try {
        const resp = await fetch('/api/v2/models/override', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: form.name.trim(),
            base_key: form.baseKey,
            transformer_path: form.transformerPath.trim(),
          }),
        });
        if (!resp.ok) {
          // Surface the validation reason inline; the section stays open.
          const err = await resp.json().catch(() => null);
          const detail = err && err.detail;
          form.error = typeof detail === 'string' ? detail
                       : (detail?.message || `Could not create composed model (HTTP ${resp.status})`);
          return;   // finally still resets pending; user can correct or collapse
        }
        this.composeOpen = false;
        this.composeForm = blankComposeForm();
        await this.loadModels();
      } catch (e) {
        this._setError(`Compose failed: ${e.message}`);
      } finally {
        form.pending = false;
      }
    },

    // ----------------------------------------------------------------
    // Preview + aspect ratio
    // ----------------------------------------------------------------

    togglePreview() {
      this.showPreview = !this.showPreview;
      if (!this.showPreview) {
        // Preview turned off: drop any live-preview frame and apply priority logic
        this._previewDataUrl = null;
        this._currentDisplayName = null;
        this._refreshDisplay();
      }
    },

    toggleInfoOverlay() { this.showInfoOverlay = !this.showInfoOverlay; },

    swapDimensions() {
      const nextW = this.height;
      const nextH = this.width;
      this.width = nextW;
      this.height = nextH;
      const ratio = this._effectiveAspectRatio();
      this._aspectRatioValue = 1 / ratio;
      this._syncAspectRatioSelection(nextW, nextH);
      this._persistUiState();
    },

    onWidthFocus() {
      this._editingDim = 'width';
      this._dimBeforeFocus = this._validDim(this.width, 512);
    },

    onHeightFocus() {
      this._editingDim = 'height';
      this._dimBeforeFocus = this._validDim(this.height, 512);
    },

    onWidthStep(dir) {
      this._stepDimension('width', dir);
    },

    onHeightStep(dir) {
      this._stepDimension('height', dir);
    },

    onWidthCommit() {
      this._commitDimension('width');
    },

    onHeightCommit() {
      this._commitDimension('height');
    },

    onWidthBlur() {
      this._commitDimension('width');
      if (this._editingDim === 'width') this._editingDim = null;
    },

    onHeightBlur() {
      this._commitDimension('height');
      if (this._editingDim === 'height') this._editingDim = null;
    },

    toggleLockAspectRatio() {
      this.lockAspectRatio = !this.lockAspectRatio;
      if (this.lockAspectRatio) {
        this._effectiveAspectRatio();
      }
    },

    onAspectRatioSelect(ratio) {
      if (ratio === 'custom') return;
      const [rw, rh] = ratio.split(':').map(Number);
      if (!rw || !rh) return;
      const exactRatio = rw / rh;
      const totalPx = this._validDim(this.width, 512) * this._validDim(this.height, 512);
      const { width, height } = this._dimensionsForRatio(totalPx, exactRatio);
      this._aspectRatioValue = exactRatio;
      this.width = width;
      this.height = height;
      this.selectedAspectRatio = ratio;
      this._persistUiState();
    },

    snapToNearestAspectRatio() {
      const w = this._validDim(this.width, 512);
      const h = this._validDim(this.height, 512);
      this.onAspectRatioSelect(this._nearestAspectRatio(w, h));
    },

    customAspectRatioLabel() {
      const w = Number(this.width);
      const h = Number(this.height);
      if (Number.isFinite(w) && w > 0 && Number.isFinite(h) && h > 0) {
        return `Custom (~${this._nearestAspectRatio(w, h).replace(':', '∶')})`;
      }
      return 'Custom';
    },

    nearestAspectRatioLabel() {
      const w = this._validDim(this.width, 512);
      const h = this._validDim(this.height, 512);
      return this._nearestAspectRatio(w, h).replace(':', '∶');
    },

    _stepDimension(axis, dir) {
      const fallback = (this._editingDim === axis && this._dimBeforeFocus) ? this._dimBeforeFocus : 512;
      const current = this._validDim(this[axis], fallback);
      const next = this._snapDim(current + dir * this.resolutionStep);
      if (this._editingDim === axis) this._dimBeforeFocus = next;
      this._applyDimensionChange(axis, next);
    },

    _commitDimension(axis) {
      const raw = Number(this[axis]);
      const fallback = (this._editingDim === axis && this._dimBeforeFocus) ? this._dimBeforeFocus : 512;
      if (!Number.isFinite(raw) || raw <= 0) {
        this[axis] = this._snapDim(fallback);
        return;
      }
      const snapped = this._snapDim(raw);
      const unchanged = this._editingDim === axis && snapped === this._dimBeforeFocus;
      if (this._editingDim === axis) this._dimBeforeFocus = snapped;
      if (unchanged) {
        this[axis] = snapped;
        return;
      }
      this._applyDimensionChange(axis, snapped);
    },

    _applyDimensionChange(axis, snappedValue) {
      const ratio = this._effectiveAspectRatio();
      if (axis === 'width') {
        this.width = snappedValue;
        if (this.lockAspectRatio) {
          this.height = this._snapDim(snappedValue / ratio);
        } else {
          this._aspectRatioValue = this.width / this.height;
          this._syncAspectRatioSelection(this.width, this.height);
          this._persistUiState();
        }
      } else {
        this.height = snappedValue;
        if (this.lockAspectRatio) {
          this.width = this._snapDim(snappedValue * ratio);
        } else {
          this._aspectRatioValue = this.width / this.height;
          this._syncAspectRatioSelection(this.width, this.height);
          this._persistUiState();
        }
      }
    },

    _applyIncomingResolution(rawW, rawH) {
      const w = this._snapDim(this._validDim(rawW, 512));
      const h = this._snapDim(this._validDim(rawH, 512));
      this.width = w;
      this.height = h;
      this._aspectRatioValue = (rawW > 0 && rawH > 0) ? (rawW / rawH) : (w / h);
      this._syncAspectRatioSelection(w, h);
    },

    _effectiveAspectRatio() {
      if (Number.isFinite(this._aspectRatioValue) && this._aspectRatioValue > 0) {
        return this._aspectRatioValue;
      }
      const w = this._validDim(this.width, 512);
      const h = this._validDim(this.height, 512);
      this._aspectRatioValue = w / h;
      return this._aspectRatioValue;
    },

    _dimensionsForRatio(totalPx, ratio) {
      const area = Math.max(256 * 256, totalPx);
      return {
        width: this._snapDim(Math.sqrt(area * ratio)),
        height: this._snapDim(Math.sqrt(area / ratio)),
      };
    },

    _nearestAspectRatio(w, h) {
      const actual = this._validDim(w, 512) / this._validDim(h, 512);
      let best = this._KNOWN_AR[0];
      let bestDist = Infinity;
      for (const entry of this._KNOWN_AR) {
        const dist = Math.abs(Math.log(actual / (entry.rw / entry.rh)));
        if (dist < bestDist) {
          bestDist = dist;
          best = entry;
        }
      }
      return best.v;
    },

    _matchesAspectRatioPreset(w, h, ratioKey) {
      const entry = this._KNOWN_AR.find(e => e.v === ratioKey);
      if (!entry) return false;
      const target = this._dimensionsForRatio(w * h, entry.rw / entry.rh);
      return target.width === w && target.height === h;
    },

    _syncAspectRatioSelection(w, h) {
      const nearest = this._nearestAspectRatio(w, h);
      this.selectedAspectRatio = this._matchesAspectRatioPreset(w, h, nearest)
        ? nearest
        : 'custom';
    },

    _validDim(val, fallback) {
      const n = Number(val);
      return Number.isFinite(n) && n > 0 ? n : fallback;
    },

    _snapDim(n) {
      return Math.max(256, Math.round(n / this.resolutionStep) * this.resolutionStep);
    },

    adoptField(field) {
      const meta = this.selectedImageMeta;
      if (!meta) return;
      switch (field) {
        case 'prompt':        this.prompt = meta.prompt || ''; break;
        case 'negPrompt':     this.negativePrompt = meta.negative_prompt || ''; break;
        case 'model':         if (meta.model_key || meta.model_name) this.selectModel(meta.model_key || '', { fallbackName: meta.model_name || '' }); break;
        case 'seed':          this.seed = meta.seed; break;
        case 'size':          this._applyIncomingResolution(meta.width, meta.height); break;
        case 'steps':         this.steps = meta.steps; break;
        case 'cfg':           this.cfg = meta.cfg; this._coerceCfgToModel(); break;
        case 'cfgRescale':    this.cfgRescale = meta.cfg_rescale_multiplier; break;
        case 'sampler':       this.sampler = meta.sampler; this._coerceSamplerToBase(); break;
        case 'predictionType': this.predictionType = meta.prediction_type || 'default'; break;
        case 'nullConditioning': this.nullConditioning = meta.null_conditioning || 'trained'; break;
        case 'nagScale':
          if (meta.nag_scale != null) this.nagScale = meta.nag_scale;
          if (meta.nag_tau != null)   this.nagTau = meta.nag_tau;
          if (meta.nag_alpha != null) this.nagAlpha = meta.nag_alpha;
          break;
        case 'frames':
          if (meta.num_frames != null) this.numFrames = meta.num_frames;
          break;
        case 'fps':
          if (meta.fps != null) this.fps = meta.fps;
          break;
      }
    },

    _updateResolutionStep() {
      const m = this.models.find(m => m.key === this.modelKey);
      this.resolutionStep = baseCapabilities(m?.base).resolutionStep;
    },

    // Sampler display names (single source for the Generate-panel select).
    _samplerLabel(s) { return SAMPLER_LABELS[s] || s; },

    // Base of the currently selected model (undefined until one is selected).
    _selectedBase() {
      return this.models.find(m => m.key === this.modelKey)?.base;
    },

    // Samplers the selected model's base can run. The list is declared once per
    // BaseSpec (backend/model_registry/bases.py → /api/v2/models/bases →
    // bases.js); offering the rest would be a lie — swap-less bases ignore the
    // choice, and a flow-prediction base dies mid-denoise on an epsilon sampler.
    // null = no restriction → every known sampler.
    samplerOptions() {
      return samplersForBase(this._selectedBase()) ?? Object.keys(SAMPLER_LABELS);
    },

    // Replace the current sampler with the base's default when it cannot run on
    // that base (index 0 of samplersForBase is the default). Called on every
    // path that can pair a sampler with a model: model switch, state restore,
    // adopting an image's settings.
    _coerceSamplerToBase() {
      const allowed = samplersForBase(this._selectedBase());
      if (allowed && !allowed.includes(this.sampler)) this.sampler = allowed[0];
    },

    // CFG value the selected model must run at (distilled cfg_locked variants,
    // diffusers-ui-zqz) — null = user's choice. Drives the input's :disabled and
    // the title in index.html.
    cfgLock() {
      return cfgLockForModel(this.models.find(m => m.key === this.modelKey));
    },

    // Whether the NAG controls should be visible for the currently selected
    // model: the base declares the `nag` capability AND the effective CFG is
    // CFG-free (cfg <= 1.0, so NAG's activation window is what the UI shows).
    // Drives the Negative-Prompt "(NAG)" badge and the NAG Strength slider.
    nagControlsVisible() {
      return !!this.genCaps().nag && (this.cfgLock() ?? this.cfg) <= 1.0;
    },

    // Whether the img2img Strength slider drives the active base: only the
    // "native" and "precomputed_timesteps" impls read params.strength —
    // "reference_edit" (FLUX.2 Klein) and "first_frame" (Wan TI2V/I2V) have
    // no strength concept, so the slider would be an inert control.
    img2imgStrengthApplies() {
      const impl = this.genCaps().img2imgImpl;
      return impl !== 'reference_edit' && impl !== 'first_frame';
    },

    snapNumFrames() {
      this.numFrames = snapVideoFrames(this.numFrames, this.genCaps());
    },

    stepNumFrames(delta) {
      const caps = this.genCaps();
      const step = Math.max(1, Number(caps.frameStep) || 4);
      const base = snapVideoFrames(this.numFrames, caps);
      this.numFrames = snapVideoFrames(base + delta * step, caps);
    },

    videoDurationLabel() {
      return formatVideoDuration(this.numFrames, this.fps);
    },

    setVideoResolutionPreset(w, h) {
      this.width = w;
      this.height = h;
      this.snapResolution();
      this._syncAspectRatioSelection(this.width, this.height);
    },

    _coerceVideoParamsToBase({ applyDefaults = false } = {}) {
      const caps = this.genCaps();
      if (caps.mediaType !== 'video') return;
      this.snapResolution();
      const offset = Math.max(1, Number(caps.frameOffset) || 1);
      if (applyDefaults || !Number.isFinite(Number(this.numFrames)) || this.numFrames < offset) {
        if (caps.defaultFrames != null) this.numFrames = caps.defaultFrames;
      }
      this.numFrames = snapVideoFrames(this.numFrames, caps);
      if (applyDefaults || !Number.isFinite(Number(this.fps)) || this.fps < 1) {
        if (caps.defaultFps != null) this.fps = caps.defaultFps;
      }
    },

    // Counterpart of _coerceSamplerToBase for the CFG lock: the input is
    // disabled while a lock is active, but persisted state, model switches and
    // adopt-from-image can still pair the field with a locked model — snap it
    // to the baked-in value on every path (the API 422s anything else).
    _coerceCfgToModel() {
      const lock = this.cfgLock();
      if (lock !== null && this.cfg !== lock) this.cfg = lock;
    },

    // Enforce model-capability invariants (resolution step, legal sampler,
    // locked CFG, video frame cadence) for the active modelKey without
    // overwriting user/adopted steps or unlocked CFG.
    _conformToModel() {
      this._updateResolutionStep();
      this._coerceSamplerToBase();
      this._coerceCfgToModel();
      this._coerceVideoParamsToBase({ applyDefaults: false });
    },

    findModelByRef(ref, fallbackName = '') {
      const candidates = [ref, fallbackName].map(s => (s || '').trim()).filter(Boolean);
      for (const needle of candidates) {
        const direct = this.models.find(mm => mm.key === needle);
        if (direct) return direct;
        const folded = needle.toLowerCase();
        const byAlias = this.models.find(mm => (mm.aliases || []).some(a => a === needle || a.toLowerCase() === folded));
        if (byAlias) return byAlias;
        const byName = this.models.find(mm => mm.name === needle || mm.name.toLowerCase() === folded);
        if (byName) return byName;
        const byHf = this.models.find(mm => {
          const hf = mm.effective_hf_id || mm.hf_id || (mm.source_type === 'hf_repo_id' ? mm.source : '');
          return hf && (hf === needle || hf.toLowerCase() === folded);
        });
        if (byHf) return byHf;
        const bySource = this.models.find(mm => mm.source === needle);
        if (bySource) return bySource;
      }
      return null;
    },

    // Switch the active model synchronously. Enforces model invariants via
    // _conformToModel(), and applies per-base/variant sampling defaults unless
    // the caller is about to populate those fields itself (e.g. adoptSettings('all')).
    selectModel(key, { applyDefaults = true, fallbackName = '' } = {}) {
      const resolved = this.findModelByRef(key, fallbackName);
      this.modelKey = resolved ? resolved.key : key;
      this._conformToModel();
      if (!applyDefaults) return;
      const m = resolved || this.models.find(mm => mm.key === this.modelKey);
      if (!m) return;
      // Steps/CFG defaults come from the base's BaseSpec (variant_defaults
      // matched against the model name first), not hardcoded per-base branches.
      const defaults = samplingDefaultsForModel(m);
      if (defaults) {
        if (defaults.steps !== null) this.steps = defaults.steps;
        if (defaults.cfg !== null) this.cfg = defaults.cfg;
      }
      // Apply video frame/fps defaults when switching to a video base.
      this._coerceVideoParamsToBase({ applyDefaults: true });
      // Variant defaults are the INITIAL value, not a constraint — re-apply the
      // lock so a spec with a null cfg (or a raced edit) still lands legal.
      this._coerceCfgToModel();
    },

    baseLabel(base) {
      return baseSpec(base)?.badge_label || base;
    },

    // Capability mirror of backend/pipeline/capabilities.py (frontend/bases.js).
    // Drives Generate-panel and Models-page control visibility per selected base.
    genCaps() {
      const m = this.models.find(mm => mm.key === this.modelKey);
      return baseCapabilities(m?.base);
    },

    // Same, for the base of an *image's* model — the info overlay describes the
    // image, not the current selection, so capability-gated rows use this.
    imageCaps(imageMeta) {
      const m = this.findModelByRef(imageMeta?.model_key, imageMeta?.model_name);
      return baseCapabilities(m?.base);
    },

    snapResolution() {
      const w = this._snapDim(this._validDim(this.width, 512));
      const h = this._snapDim(this._validDim(this.height, 512));
      if (w !== this.width || h !== this.height) {
        this.width = w;
        this.height = h;
        this._syncAspectRatioSelection(w, h);
      }
    },

    _snap(n) { return Math.max(256, Math.round(n / this.resolutionStep) * this.resolutionStep); },

    // ----------------------------------------------------------------
    // Textual Inversion autocomplete
    // ----------------------------------------------------------------

    onPromptInput(event) {
      const textarea = this.$refs.promptTextarea;
      const pos = textarea.selectionStart;
      const text = this.prompt;

      // Find the last '<' before the cursor that isn't closed by a '>' before the cursor.
      const before = text.slice(0, pos);
      const ltIdx = before.lastIndexOf('<');
      if (ltIdx === -1 || before.includes('>', ltIdx + 1)) {
        this.tiAutocomplete.visible = false;
        return;
      }

      const query = before.slice(ltIdx + 1).toLowerCase();
      this.tiAutocomplete.triggerStart = ltIdx;
      this.tiAutocomplete.matches = this.embeddings.filter(e =>
        e.name.toLowerCase().includes(query)
      );
      this.tiAutocomplete.index = 0;
      this.tiAutocomplete.visible = true;

      // Position the popup near the cursor.
      const lines = before.slice(ltIdx).split('\n');
      this.tiAutocomplete.top = lines.length * 20 + 24;  // ~20px per line
      this.tiAutocomplete.left = 8;
    },

    insertTiToken(name) {
      const textarea = this.$refs.promptTextarea;
      const pos = textarea.selectionStart;
      const text = this.prompt;
      const start = this.tiAutocomplete.triggerStart;

      // Replace from '<' to cursor with '<name>'
      const before = text.slice(0, start);
      const after = text.slice(pos);
      this.prompt = before + '<' + name + '>' + after;
      this.tiAutocomplete.visible = false;

      // Move cursor to after the inserted token
      this.$nextTick(() => {
        const newPos = start + name.length + 2;  // < + name + >
        textarea.setSelectionRange(newPos, newPos);
        textarea.focus();
      });
    },

    // ----------------------------------------------------------------
    // Gallery navigation
    // ----------------------------------------------------------------

    navigateToGallery(boardId, imageName) {
      if (!boardId) return;
      this.activeTab = 'generate';
      window.dispatchEvent(new CustomEvent('navigate-board', {
        detail: { boardId, imageName },
      }));
    },

    // ----------------------------------------------------------------
    // Keyboard shortcuts
    // ----------------------------------------------------------------

    setupKeyboardShortcuts() {
      document.addEventListener('keydown', (e) => {
        const meta     = e.metaKey || e.ctrlKey;
        const isTyping = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);

        if (meta && e.key === 'Enter') {
          e.preventDefault();
          this._commitFocusedLoraStrength();
          this.generate(e.shiftKey ? 1 : 0);
          return;
        }

        if (!isTyping && e.altKey && !meta && !e.shiftKey) {
          if (e.key === 'ArrowLeft')  { e.preventDefault(); this.goBack();    return; }
          if (e.key === 'ArrowRight') { e.preventDefault(); this.goForward(); return; }
        }

        if (!isTyping && !meta && !e.altKey && e.key === '*') { e.preventDefault(); this.toggleStar(); return; }

        if (!isTyping && !meta && !e.altKey && !e.shiftKey) {
          switch (e.key.toUpperCase()) {
            case '[': e.preventDefault(); this.goBack();               break;
            case ']': e.preventDefault(); this.goForward();            break;
            case '1': e.preventDefault(); this.activeTab = 'generate'; break;
            case '2': e.preventDefault(); this.activeTab = 'queue';    break;
            case '3': e.preventDefault(); this.activeTab = 'errors';   break;
            case '5': e.preventDefault(); this.activeTab = 'models';   break;
            case 'G': e.preventDefault(); Layout.toggleRight();        break;
            case 'T': e.preventDefault(); Layout.toggleLeft();         break;
            case 'P': e.preventDefault(); this.adoptSettings('prompt'); break;
            case 'S': e.preventDefault(); this.adoptSettings('seed');   break;
            case 'D': e.preventDefault(); this.adoptSettings('size');   break;
            case 'A': e.preventDefault(); this.adoptSettings('all');    break;
            case 'N': e.preventDefault(); this.adoptSettings('negative'); break;
            case 'M': e.preventDefault(); this.adoptSettings('model');    break;
            case 'R': e.preventDefault(); this.adoptSettings('steps');    break;
            case 'L': e.preventDefault(); this.adoptSettings('loras');    break;
            case 'V': e.preventDefault(); this.togglePreview();         break;
            case 'I': e.preventDefault(); this.toggleInfoOverlay();     break;
            case 'F': e.preventDefault(); this.toggleStar();            break;
          }
        }
      });
    },
  };
}

window.app = app;
