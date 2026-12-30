/* frontend/workspaces.js — Hot-swappable gallery DB & images workspaces panel */

function workspacesPanel() {
  return {
    activePath: '',
    activeWorkspace: null,
    workspaces: [],
    loading: false,
    switchingPath: null,
    newPath: '',
    newName: '',
    errorMessage: '',
    errorTraceback: '',
    infoMessage: '',
    pendingInit: null, // { path, name } when folder has no gallery.db yet
    editingPath: null,
    editName: '',

    async init() {
      await this.loadWorkspaces();
      window.addEventListener('ws-gallery-event', (e) => {
        const msg = e.detail;
        if (msg && msg.event === 'workspace_switched') {
          this.loadWorkspaces();
        }
      });
    },

    async loadWorkspaces() {
      this.loading = true;
      try {
        const resp = await fetch('/api/v1/workspaces/');
        if (!resp.ok) return;
        const data = await resp.json();
        this.activePath = data.active_path || '';
        this.activeWorkspace = data.active_workspace || null;
        this.workspaces = Array.isArray(data.workspaces) ? data.workspaces : [];
        window.dispatchEvent(new CustomEvent('workspace-changed', {
          detail: {
            path: this.activePath,
            name: this.activeWorkspace?.name || '',
          },
        }));
      } catch (_) {
        // Ignore transient errors on initial load
      } finally {
        this.loading = false;
      }
    },

    async submitNewWorkspace() {
      const path = (this.newPath || '').trim();
      if (!path || this.switchingPath) return;
      const name = (this.newName || '').trim() || null;
      await this.switchTo(path, name, false);
    },

    async _readJsonSafe(resp) {
      const text = await resp.text();
      if (!text) return {};
      try {
        return JSON.parse(text);
      } catch (_) {
        return { detail: text };
      }
    },

    async switchTo(path, name = null, createIfMissing = false) {
      if (!path || this.switchingPath) return;
      this.switchingPath = path;
      this.errorMessage = '';
      this.errorTraceback = '';
      this.infoMessage = '';
      try {
        const body = { path, create_if_missing: !!createIfMissing };
        if (name) body.name = name;
        const resp = await fetch('/api/v1/workspaces/switch', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        const data = await this._readJsonSafe(resp);
        if (resp.status === 409 && data.code === 'needs_init') {
          this.pendingInit = {
            path: data.path || path,
            name: name || '',
          };
          return;
        }
        if (!resp.ok) {
          this.errorMessage = data.detail || `Failed to switch workspace (${resp.status})`;
          this.errorTraceback = data.traceback || '';
          return;
        }
        this.pendingInit = null;
        if (path === (this.newPath || '').trim() || data.active_path === (this.newPath || '').trim()) {
          this.newPath = '';
          this.newName = '';
        }
        const label = data.workspace?.name || data.active_path;
        this.infoMessage = data.changed
          ? `Switched active workspace to "${label}".`
          : `Already using workspace "${label}".`;
        await this.loadWorkspaces();
      } catch (err) {
        this.errorMessage = `Network error: ${err.message || err}`;
      } finally {
        this.switchingPath = null;
      }
    },

    async confirmInit() {
      if (!this.pendingInit) return;
      const { path, name } = this.pendingInit;
      await this.switchTo(path, name || null, true);
    },

    cancelInit() {
      this.pendingInit = null;
      this.infoMessage = 'Cancelled workspace initialization.';
    },

    startRename(ws) {
      this.editingPath = ws.path;
      this.editName = ws.name || '';
      this.errorMessage = '';
    },

    cancelRename() {
      this.editingPath = null;
      this.editName = '';
    },

    async commitRename(ws) {
      if (this.editingPath !== ws.path) return;
      const trimmed = (this.editName || '').trim();
      this.editingPath = null;
      if (!trimmed || trimmed === ws.name) return;
      this.errorMessage = '';
      try {
        const resp = await fetch('/api/v1/workspaces/', {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: ws.path, name: trimmed }),
        });
        const data = await this._readJsonSafe(resp);
        if (!resp.ok) {
          this.errorMessage = data.detail || `Failed to rename workspace (${resp.status})`;
          this.errorTraceback = data.traceback || '';
          return;
        }
        await this.loadWorkspaces();
      } catch (err) {
        this.errorMessage = `Network error: ${err.message || err}`;
      }
    },

    async removeWorkspace(ws) {
      if (ws.active) return;
      this.errorMessage = '';
      this.infoMessage = '';
      try {
        const resp = await fetch(
          `/api/v1/workspaces/?path=${encodeURIComponent(ws.path)}`,
          { method: 'DELETE' }
        );
        const data = await this._readJsonSafe(resp);
        if (!resp.ok) {
          this.errorMessage = data.detail || `Failed to remove workspace (${resp.status})`;
          this.errorTraceback = data.traceback || '';
          return;
        }
        await this.loadWorkspaces();
      } catch (err) {
        this.errorMessage = `Network error: ${err.message || err}`;
      }
    },

    statusLabel(ws) {
      if (!ws.exists) return 'Unavailable';
      if (!ws.initialized) return 'Uninitialized';
      return 'Ready';
    },

    statusClass(ws) {
      if (!ws.exists) return 'is-missing';
      if (!ws.initialized) return 'is-uninit';
      return 'is-ready';
    },
  };
}

window.workspacesPanel = workspacesPanel;
