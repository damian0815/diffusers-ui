/* frontend/sync.js — Additive instance-to-instance & local folder sync panel */

function syncPanel() {
  return {
    sourceType: 'url', // 'url' | 'folder'
    sourceUrl: '',
    folderPath: '',
    savedSources: [],
    preview: null,
    previewLoading: false,
    previewError: '',
    matchedFolders: null,
    matchingFolders: false,
    selectedFolderPaths: [],
    scanProgress: null,
    checkProgress: null,
    selectedBoardIds: [],
    syncStarred: true,
    starting: false,
    actionError: '',
    errorsExpanded: false,
    _lastStatusUpdateMs: 0,
    _pollTimer: null,
    status: {
      state: 'idle',
      phase: 'idle',
      source_url: null,
      source_type: 'url',
      current_board: null,
      current_file: null,
      scanned_dirs: 0,
      scanned_images: 0,
      total_boards: 0,
      completed_boards: 0,
      total_images: 0,
      copied_images: 0,
      starred_images: 0,
      skipped_images: 0,
      failed_images: 0,
      bytes_transferred: 0,
      started_at: null,
      finished_at: null,
      last_activity_at: null,
      error: null,
      errors: [],
    },

    async init() {
      await Promise.all([this.loadSources(), this.loadStatus()]);
      window.addEventListener('ws-gallery-event', (e) => {
        const msg = e.detail;
        if (!msg) return;
        if (msg.event === 'sync_scan_progress' && msg.data && this.previewLoading) {
          this.scanProgress = msg.data;
        } else if (msg.event === 'sync_check_progress' && msg.data && this.previewLoading) {
          this.checkProgress = msg.data;
        } else if (msg.event === 'sync_progress' && msg.data) {
          this._applyStatus(msg.data);
        } else if (msg.event === 'sync_completed' && msg.data) {
          this._applyStatus(msg.data);
          this.loadSources();
        } else if (msg.event === 'workspace_switched') {
          this.preview = null;
          this.matchedFolders = null;
          this.selectedFolderPaths = [];
          this.selectedBoardIds = [];
        }
      });
    },

    _applyStatus(nextStatus) {
      this._lastStatusUpdateMs = Date.now();
      this.status = {
        ...this.status,
        ...nextStatus,
        errors: Array.isArray(nextStatus.errors) ? nextStatus.errors : [],
      };
      this._syncPollTimer();
      window.dispatchEvent(new CustomEvent('sync-status-changed', {
        detail: { state: this.status.state },
      }));
    },

    _syncPollTimer() {
      if (this.isActive()) {
        if (!this._pollTimer) {
          this._pollTimer = setInterval(() => {
            if (!this.isActive()) {
              this._syncPollTimer();
              return;
            }
            if (Date.now() - this._lastStatusUpdateMs >= 3000) {
              this.loadStatus();
            }
          }, 2000);
        }
      } else if (this._pollTimer) {
        clearInterval(this._pollTimer);
        this._pollTimer = null;
      }
    },

    async loadSources() {
      try {
        const resp = await fetch('/api/v1/sync/sources');
        if (!resp.ok) return;
        const data = await resp.json();
        this.savedSources = data.sources || [];
      } catch (_) {}
    },

    async loadStatus() {
      try {
        const resp = await fetch('/api/v1/sync/status');
        if (!resp.ok) return;
        const data = await resp.json();
        this._applyStatus(data);
        if (data.source_url) {
          const st = data.source_type || 'url';
          if (st === 'folder' && !this.folderPath) {
            this.folderPath = data.source_url;
          } else if (st !== 'folder' && !this.sourceUrl) {
            this.sourceUrl = data.source_url;
          }
          if (this.isActive()) {
            this.sourceType = st;
          }
        }
      } catch (_) {}
    },

    setSourceType(type) {
      if (this.sourceType === type || this.previewLoading || this.matchingFolders || this.isActive()) return;
      this.sourceType = type;
      this.preview = null;
      this.matchedFolders = null;
      this.selectedFolderPaths = [];
      this.selectedBoardIds = [];
      this.previewError = '';
      this.actionError = '';
    },

    currentSourceInput() {
      return (this.sourceType === 'folder' ? this.folderPath : this.sourceUrl || '').trim();
    },

    filteredSavedSources() {
      return this.savedSources.filter(s => (s.source_type || 'url') === this.sourceType);
    },

    pickSavedSource(src) {
      const st = src.source_type || 'url';
      this.sourceType = st;
      if (st === 'folder') {
        this.folderPath = src.url;
      } else {
        this.sourceUrl = src.url;
      }
      this.previewError = '';
      this.checkSource();
    },

    async removeSavedSource(src) {
      try {
        const st = src.source_type || 'url';
        const resp = await fetch(
          `/api/v1/sync/sources?url=${encodeURIComponent(src.url)}&source_type=${encodeURIComponent(st)}`,
          { method: 'DELETE' }
        );
        if (resp.ok) {
          this.savedSources = this.savedSources.filter(
            s => !(s.url === src.url && (s.source_type || 'url') === st)
          );
        }
      } catch (_) {}
    },

    async checkSource() {
      const value = this.currentSourceInput();
      if (!value || this.previewLoading || this.matchingFolders) return;
      const type = this.sourceType;
      this.previewError = '';
      this.actionError = '';

      if (type === 'folder') {
        this.matchingFolders = true;
        this.preview = null;
        this.selectedBoardIds = [];
        try {
          const resp = await fetch('/api/v1/sync/match-folders', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ pattern: value }),
          });
          const data = await resp.json();
          if (!resp.ok) {
            this.matchedFolders = null;
            this.selectedFolderPaths = [];
            this.previewError = data.detail || `Failed to match folders (${resp.status})`;
            return;
          }
          this.folderPath = data.pattern || value;
          if (data.is_regex) {
            this.matchedFolders = data;
            this.selectedFolderPaths = (data.folders || []).map(f => f.path);
            return;
          }
          this.matchedFolders = null;
          this.selectedFolderPaths = [];
        } catch (err) {
          this.matchedFolders = null;
          this.selectedFolderPaths = [];
          this.previewError = `Network error: ${err.message || err}`;
          return;
        } finally {
          this.matchingFolders = false;
        }
        await this._runPreview(this.folderPath, 'folder', null);
        return;
      }

      this.matchedFolders = null;
      this.selectedFolderPaths = [];
      await this._runPreview(value, type, null);
    },

    async scanSelectedFolders() {
      if (!this.matchedFolders || this.selectedFolderPaths.length === 0 || this.previewLoading) return;
      await this._runPreview(
        this.matchedFolders.pattern || this.currentSourceInput(),
        'folder',
        [...this.selectedFolderPaths],
      );
    },

    async _runPreview(value, type, folderPaths) {
      this.previewLoading = true;
      this.previewError = '';
      this.actionError = '';
      this.scanProgress = null;
      this.checkProgress = null;
      try {
        const body = { source_url: value, source_type: type };
        if (type === 'folder' && Array.isArray(folderPaths)) {
          body.folder_paths = folderPaths;
        }
        const resp = await fetch('/api/v1/sync/preview', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        const data = await resp.json();
        if (!resp.ok) {
          this.preview = null;
          this.selectedBoardIds = [];
          this.previewError = data.detail || `Failed to inspect source (${resp.status})`;
          return;
        }
        this.preview = data;
        if (type === 'folder') {
          this.folderPath = data.source_url || value;
        } else {
          this.sourceUrl = data.source_url || value;
        }
        this.selectedBoardIds = (data.boards || []).map(b => b.remote_board_id);
      } catch (err) {
        this.preview = null;
        this.selectedBoardIds = [];
        this.previewError = `Network error: ${err.message || err}`;
      } finally {
        this.previewLoading = false;
        this.scanProgress = null;
        this.checkProgress = null;
      }
    },

    allFoldersSelected() {
      const folders = this.matchedFolders?.folders || [];
      return folders.length > 0 && this.selectedFolderPaths.length === folders.length;
    },

    toggleAllFolders() {
      const folders = this.matchedFolders?.folders || [];
      if (this.allFoldersSelected()) {
        this.selectedFolderPaths = [];
      } else {
        this.selectedFolderPaths = folders.map(f => f.path);
      }
    },

    toggleFolder(folderPath) {
      if (this.selectedFolderPaths.includes(folderPath)) {
        this.selectedFolderPaths = this.selectedFolderPaths.filter(p => p !== folderPath);
      } else {
        this.selectedFolderPaths = [...this.selectedFolderPaths, folderPath];
      }
    },

    allBoardsSelected() {
      const boards = this.preview?.boards || [];
      return boards.length > 0 && this.selectedBoardIds.length === boards.length;
    },

    toggleAllBoards() {
      const boards = this.preview?.boards || [];
      if (this.allBoardsSelected()) {
        this.selectedBoardIds = [];
      } else {
        this.selectedBoardIds = boards.map(b => b.remote_board_id);
      }
    },

    toggleBoard(boardId) {
      if (this.selectedBoardIds.includes(boardId)) {
        this.selectedBoardIds = this.selectedBoardIds.filter(id => id !== boardId);
      } else {
        this.selectedBoardIds = [...this.selectedBoardIds, boardId];
      }
    },

    selectedNewImages() {
      const selected = new Set(this.selectedBoardIds);
      return (this.preview?.boards || [])
        .filter(b => selected.has(b.remote_board_id))
        .reduce((sum, b) => sum + (b.new_images || 0), 0);
    },

    selectedStarUpdates() {
      const selected = new Set(this.selectedBoardIds);
      return (this.preview?.boards || [])
        .filter(b => selected.has(b.remote_board_id))
        .reduce((sum, b) => sum + (b.star_updates || 0), 0);
    },

    startButtonLabel() {
      if (this.starting) return 'Starting…';
      const isFolder = (this.preview?.source_type || this.sourceType) === 'folder';
      const parts = [`${this.selectedNewImages()} new`];
      if (!isFolder && this.syncStarred && this.selectedStarUpdates() > 0) {
        parts.push(`${this.selectedStarUpdates()} ★`);
      }
      return `${isFolder ? 'Start Import' : 'Start Sync'} (${parts.join(', ')})`;
    },

    isActive() {
      return this.status.state === 'running' || this.status.state === 'paused';
    },

    async startSync() {
      const type = this.preview?.source_type || this.sourceType;
      const value = (this.preview?.source_url || this.currentSourceInput() || '').trim();
      if (!value || this.starting || this.isActive()) return;
      this.starting = true;
      this.actionError = '';
      this.errorsExpanded = false;
      try {
        const body = { source_url: value, source_type: type };
        if (this.preview && this.preview.boards?.length) {
          body.board_ids = [...this.selectedBoardIds];
        }
        if (type === 'url') {
          body.sync_starred = !!this.syncStarred;
        }
        if (type === 'folder' && this.matchedFolders?.is_regex && this.selectedFolderPaths.length) {
          body.folder_paths = [...this.selectedFolderPaths];
        }
        const resp = await fetch('/api/v1/sync/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        const data = await resp.json();
        if (!resp.ok) {
          this.actionError = data.detail || `Could not start sync (${resp.status})`;
          return;
        }
        this._applyStatus(data);
        this.loadSources();
      } catch (err) {
        this.actionError = `Network error: ${err.message || err}`;
      } finally {
        this.starting = false;
      }
    },

    async pauseSync() {
      this.actionError = '';
      try {
        const resp = await fetch('/api/v1/sync/pause', { method: 'POST' });
        const data = await resp.json();
        if (!resp.ok) {
          this.actionError = data.detail || `Could not pause sync (${resp.status})`;
          return;
        }
        this._applyStatus(data);
      } catch (err) {
        this.actionError = `Network error: ${err.message || err}`;
      }
    },

    async resumeSync() {
      this.actionError = '';
      try {
        const resp = await fetch('/api/v1/sync/resume', { method: 'POST' });
        const data = await resp.json();
        if (!resp.ok) {
          this.actionError = data.detail || `Could not resume sync (${resp.status})`;
          return;
        }
        this._applyStatus(data);
      } catch (err) {
        this.actionError = `Network error: ${err.message || err}`;
      }
    },

    async stopSync() {
      this.actionError = '';
      try {
        const resp = await fetch('/api/v1/sync/stop', { method: 'POST' });
        const data = await resp.json();
        if (!resp.ok) {
          this.actionError = data.detail || `Could not stop sync (${resp.status})`;
          return;
        }
        this._applyStatus(data);
      } catch (err) {
        this.actionError = `Network error: ${err.message || err}`;
      }
    },

    processedImages() {
      return (this.status.copied_images || 0)
        + (this.status.starred_images || 0)
        + (this.status.skipped_images || 0)
        + (this.status.failed_images || 0);
    },

    progressPercent() {
      const total = this.status.total_images || 0;
      if (total <= 0) {
        return this.status.state === 'completed' ? 100 : 0;
      }
      return Math.min(100, Math.round((this.processedImages() / total) * 100));
    },

    isScanning() {
      return this.status.state === 'running' && this.status.phase === 'scanning';
    },

    isCheckIndeterminate() {
      const p = this.checkProgress;
      if (!p || p.phase === 'listing_boards') return true;
      if (p.phase === 'comparing') return false;
      return (p.total_images || 0) <= 0 && (p.total_boards || 0) <= 0;
    },

    checkProgressPercent() {
      const p = this.checkProgress;
      if (!p || this.isCheckIndeterminate()) return 0;
      if (p.phase === 'comparing') return 100;
      if ((p.total_images || 0) > 0) {
        return Math.min(100, Math.round(((p.checked_images || 0) / p.total_images) * 100));
      }
      if ((p.total_boards || 0) > 0) {
        return Math.min(100, Math.round(((p.completed_boards || 0) / p.total_boards) * 100));
      }
      return 0;
    },

    checkProgressText() {
      const p = this.checkProgress;
      if (!p || p.phase === 'listing_boards') return 'Connecting to remote…';
      if (p.phase === 'comparing') return 'Comparing with local gallery…';
      const boards = `${p.completed_boards || 0} / ${p.total_boards || 0} board${p.total_boards === 1 ? '' : 's'}`;
      const pct = this.checkProgressPercent();
      if ((p.total_images || 0) > 0) {
        return `Checking… ${boards} · ${p.checked_images || 0} / ${p.total_images} images (${pct}%)`;
      }
      if ((p.checked_images || 0) > 0) {
        return `Checking… ${boards} · ${p.checked_images} images (${pct}%)`;
      }
      return `Checking… ${boards} (${pct}%)`;
    },

    formatThroughput() {
      const bytes = Number(this.status.bytes_transferred) || 0;
      if (bytes <= 0 || !this.status.started_at) return '';
      const startMs = Date.parse(this.status.started_at);
      if (Number.isNaN(startMs)) return '';
      const endMs = this.status.finished_at ? Date.parse(this.status.finished_at) : Date.now();
      const elapsedS = Math.max(0.2, (endMs - startMs) / 1000);
      return `${this.formatBytes(bytes / elapsedS)}/s`;
    },

    formatTimeRemaining() {
      if (this.status.state !== 'running' || this.isScanning() || !this.status.started_at) return '';
      const total = this.status.total_images || 0;
      const remaining = Math.max(0, total - this.processedImages());
      if (remaining <= 0) return '';
      const workDone = (this.status.copied_images || 0) + (this.status.failed_images || 0);
      if (workDone <= 0) return 'calculating…';
      const startMs = Date.parse(this.status.started_at);
      if (Number.isNaN(startMs)) return '';
      const elapsedS = Math.max(0.2, (Date.now() - startMs) / 1000);
      const rate = workDone / elapsedS;
      if (rate <= 0) return '';
      return this.formatDuration(remaining / rate);
    },

    formatDuration(seconds) {
      const s = Math.max(0, Math.round(Number(seconds) || 0));
      if (s < 60) return `${s}s`;
      const mins = Math.floor(s / 60);
      const remS = s % 60;
      if (mins < 60) return `${mins}m ${remS}s`;
      const hrs = Math.floor(mins / 60);
      const remM = mins % 60;
      if (hrs < 24) return `${hrs}h ${remM}m`;
      const days = Math.floor(hrs / 24);
      const remH = hrs % 24;
      return `${days}d ${remH}h`;
    },

    formatBytes(bytes) {
      const n = Number(bytes) || 0;
      if (n < 1024) return `${n} B`;
      if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
      if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
      return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
    },
  };
}

window.syncPanel = syncPanel;
