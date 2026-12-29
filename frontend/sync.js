/* frontend/sync.js — Additive instance-to-instance sync panel */

function syncPanel() {
  return {
    sourceUrl: '',
    savedSources: [],
    preview: null,
    previewLoading: false,
    previewError: '',
    selectedBoardIds: [],
    starting: false,
    actionError: '',
    errorsExpanded: false,
    status: {
      state: 'idle',
      source_url: null,
      current_board: null,
      total_boards: 0,
      completed_boards: 0,
      total_images: 0,
      copied_images: 0,
      skipped_images: 0,
      failed_images: 0,
      bytes_transferred: 0,
      started_at: null,
      finished_at: null,
      error: null,
      errors: [],
    },

    async init() {
      await Promise.all([this.loadSources(), this.loadStatus()]);
      window.addEventListener('ws-gallery-event', (e) => {
        const msg = e.detail;
        if (!msg) return;
        if (msg.event === 'sync_progress' && msg.data) {
          this._applyStatus(msg.data);
        } else if (msg.event === 'sync_completed' && msg.data) {
          this._applyStatus(msg.data);
          this.loadSources();
        }
      });
    },

    _applyStatus(nextStatus) {
      this.status = {
        ...this.status,
        ...nextStatus,
        errors: Array.isArray(nextStatus.errors) ? nextStatus.errors : [],
      };
      window.dispatchEvent(new CustomEvent('sync-status-changed', {
        detail: { state: this.status.state },
      }));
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
        if (!this.sourceUrl && data.source_url) {
          this.sourceUrl = data.source_url;
        }
      } catch (_) {}
    },

    pickSavedSource(url) {
      this.sourceUrl = url;
      this.previewError = '';
      this.checkSource();
    },

    async removeSavedSource(url) {
      try {
        const resp = await fetch(`/api/v1/sync/sources?url=${encodeURIComponent(url)}`, {
          method: 'DELETE',
        });
        if (resp.ok) {
          this.savedSources = this.savedSources.filter(s => s.url !== url);
        }
      } catch (_) {}
    },

    async checkSource() {
      const url = (this.sourceUrl || '').trim();
      if (!url || this.previewLoading) return;
      this.previewLoading = true;
      this.previewError = '';
      this.actionError = '';
      try {
        const resp = await fetch('/api/v1/sync/preview', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ source_url: url }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          this.preview = null;
          this.selectedBoardIds = [];
          this.previewError = data.detail || `Failed to inspect source (${resp.status})`;
          return;
        }
        this.preview = data;
        this.sourceUrl = data.source_url || url;
        this.selectedBoardIds = (data.boards || []).map(b => b.remote_board_id);
      } catch (err) {
        this.preview = null;
        this.selectedBoardIds = [];
        this.previewError = `Network error: ${err.message || err}`;
      } finally {
        this.previewLoading = false;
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

    isActive() {
      return this.status.state === 'running' || this.status.state === 'paused';
    },

    async startSync() {
      const url = (this.preview?.source_url || this.sourceUrl || '').trim();
      if (!url || this.starting || this.isActive()) return;
      this.starting = true;
      this.actionError = '';
      this.errorsExpanded = false;
      try {
        const body = { source_url: url };
        if (this.preview && this.preview.boards?.length) {
          body.board_ids = [...this.selectedBoardIds];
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
