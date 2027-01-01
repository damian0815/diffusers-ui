import json
import uuid
from dataclasses import asdict
from pathlib import Path

from backend.domain import (
    ModelEntry,
    MergeComponent,
    RemoteModelSource,
    VALID_QUANTIZATIONS,
    _normalize_aliases,
    _normalize_remote_sources,
)
from backend.model_registry.bases import BASE_SPECS
from backend.pipeline.capabilities import capabilities_for


class ModelNotFoundError(Exception):
    """Raised when a model key does not exist in the registry."""


class ModelMergeError(ValueError):
    """Raised when a merge or composed-model (transformer override)
    specification is invalid.

    For structural errors (missing key, non-sana, nested merge, bad weight,
    too few components) `incompatible` is None and str(exc) is the message.
    For architecture mismatches, `incompatible` maps component key ->
    human-readable reason, so the API can surface it per model row.
    """

    def __init__(self, message: str, incompatible: dict[str, str] | None = None):
        super().__init__(message)
        self.incompatible = incompatible


class QuantizationNotSupportedError(ValueError):
    """Raised when a quantization setting is not a recognized value
    (VALID_QUANTIZATIONS) or is registered for a base whose capability row
    does not honor it. API maps it to a 400."""


class ModelAliasConflictError(ValueError):
    """Raised when an explicit model alias collides with another registered
    model's key or explicit alias. API maps it to a 409."""


def _validate_quantization(base: str, quantization: str | None) -> None:
    """Shared registry gate (created by diffusers-ui-2e7.8; the temporary
    pending-bead guard was replaced by the BaseSpec capability check in
    diffusers-ui-hrp.2).

    Two checks, in this order:
    1. VALUE check for EVERY base: only VALID_QUANTIZATIONS members pass, so
       bogus strings ('fp8', 'INT4', ...) can never register and then silently
       load unquantized.
    2. CAPABILITY check: bases whose BaseSpec capabilities row says
       quantization=False reject any non-None quantization.
    """
    if quantization not in VALID_QUANTIZATIONS:
        raise QuantizationNotSupportedError(
            f"{quantization!r} is not a valid quantization setting — choose "
            f"'int8' or 'int4', or leave it unset (null)."
        )
    if quantization is not None and not capabilities_for(base).quantization:
        raise QuantizationNotSupportedError(
            f"Quantized ({quantization!r}) loading is not supported for base "
            f"{base!r} (capabilities.quantization is False). Register "
            f"unquantized for now."
        )


class ModelRegistry:
    """
    Reads and writes models.json.
    One entry per registered model. Keys are stable UUIDs.
    """

    def __init__(self, path: Path):
        self._path = path
        self._entries: dict[str, ModelEntry] = {}
        self._load()

    def all(self) -> list[ModelEntry]:
        return list(self._entries.values())

    def get(self, key: str) -> ModelEntry | None:
        return self._entries.get(key)

    def resolve(self, ref: str | None) -> ModelEntry | None:
        """Resolve any model reference to its registered ModelEntry.

        Precedence (most specific first):
        1. Exact registry ``key`` (UUID)
        2. Explicit ``aliases`` (exact, then case-insensitive)
        3. Human-readable ``name`` (exact, then case-insensitive)
        4. Canonical HuggingFace repo ID (``effective_hf_id``, exact then case-insensitive)
        5. Exact ``source`` string (e.g. local path)
        """
        if not ref or not isinstance(ref, str):
            return None
        needle = ref.strip()
        if not needle:
            return None

        direct = self._entries.get(needle)
        if direct is not None:
            return direct

        entries = list(self._entries.values())
        folded = needle.lower()

        # 2. Explicit aliases
        for entry in entries:
            if needle in entry.aliases:
                return entry
        for entry in entries:
            if any(a.lower() == folded for a in entry.aliases):
                return entry

        # 3. Human-readable name
        for entry in entries:
            if entry.name == needle:
                return entry
        for entry in entries:
            if entry.name.lower() == folded:
                return entry

        # 4. Canonical HF repo ID
        for entry in entries:
            hf = entry.effective_hf_id
            if hf and hf == needle:
                return entry
        for entry in entries:
            hf = entry.effective_hf_id
            if hf and hf.lower() == folded:
                return entry

        # 5. Exact source fallback
        for entry in entries:
            if entry.source == needle:
                return entry

        return None

    def resolve_any(self, *refs: str | None) -> ModelEntry | None:
        """Return the first registered ModelEntry matching any of *refs*."""
        for ref in refs:
            entry = self.resolve(ref)
            if entry is not None:
                return entry
        return None

    def _validate_aliases(self, key: str | None, aliases: list[str]) -> list[str]:
        normalized = _normalize_aliases(aliases)
        for alias in normalized:
            folded = alias.lower()
            for other in self._entries.values():
                if other.key == key:
                    continue
                if other.key.lower() == folded or any(
                    existing.lower() == folded for existing in other.aliases
                ):
                    raise ModelAliasConflictError(
                        f"Alias {alias!r} is already used by model {other.name!r} ({other.key})."
                    )
        return normalized

    def add(self, entry: ModelEntry) -> ModelEntry:
        """Add an entry to the registry and persist. Returns the entry."""
        self._entries[entry.key] = entry
        self._save()
        return entry

    def register_new(
        self,
        name: str,
        base: str,
        source: str,
        source_type: str,
        hf_api_key: str | None = None,
        quantization: str | None = None,
        vae_tiling: bool = False,
        use_compel: bool = True,
        cfg_locked: bool | None = None,
        aliases: list[str] | None = None,
        hf_id: str | None = None,
        remote_sources: dict[str, RemoteModelSource | dict | str] | None = None,
    ) -> ModelEntry:
        """Create a new entry with a generated UUID key and register it.

        Raises ValueError for bases unknown to the BaseSpec registry (API
        maps it to HTTP 400), so base validity lives in exactly one place.
        """
        if base not in BASE_SPECS:
            raise ValueError(
                f"Unknown model base {base!r} — known bases: "
                f"{', '.join(BASE_SPECS)}"
            )
        _validate_quantization(base, quantization)
        clean_aliases = self._validate_aliases(None, aliases or [])
        entry = ModelEntry(
            key=str(uuid.uuid4()),
            name=name,
            base=base,
            source=source,
            source_type=source_type,  # type: ignore[arg-type]
            hf_api_key=hf_api_key,
            quantization=quantization,
            vae_tiling=vae_tiling,
            use_compel=use_compel,
            cfg_locked=cfg_locked,
            aliases=clean_aliases,
            hf_id=hf_id,
            remote_sources=_normalize_remote_sources(remote_sources),
        )
        return self.add(entry)

    def rename(self, key: str, new_name: str) -> ModelEntry:
        """Rename a registered model. Raises ModelNotFoundError if key missing."""
        entry = self._entries.get(key)
        if entry is None:
            raise ModelNotFoundError(f"No model with key {key!r}")
        entry.name = new_name
        self._save()
        return entry

    def update_quantization(self, key: str, quantization: str | None) -> ModelEntry:
        """Set the quantization level for a registered model."""
        entry = self._entries.get(key)
        if entry is None:
            raise ModelNotFoundError(f"No model with key {key!r}")
        _validate_quantization(entry.base, quantization)
        entry.quantization = quantization
        self._save()
        return entry

    def update_vae_tiling(self, key: str, enabled: bool) -> ModelEntry:
        """Enable or disable VAE tiling for a registered model."""
        entry = self._entries.get(key)
        if entry is None:
            raise ModelNotFoundError(f"No model with key {key!r}")
        entry.vae_tiling = bool(enabled)
        self._save()
        return entry

    def update_use_compel(self, key: str, enabled: bool) -> ModelEntry:
        """Enable or disable Compel prompt encoding for a registered model."""
        entry = self._entries.get(key)
        if entry is None:
            raise ModelNotFoundError(f"No model with key {key!r}")
        entry.use_compel = bool(enabled)
        self._save()
        return entry

    def update_cfg_locked(self, key: str, locked: bool) -> ModelEntry:
        """Explicitly lock (CFG=0) or unlock CFG for a registered model."""
        entry = self._entries.get(key)
        if entry is None:
            raise ModelNotFoundError(f"No model with key {key!r}")
        entry.cfg_locked = bool(locked)
        self._save()
        return entry

    def update_aliases(self, key: str, aliases: list[str]) -> ModelEntry:
        """Replace the explicit alias list for a registered model."""
        entry = self._entries.get(key)
        if entry is None:
            raise ModelNotFoundError(f"No model with key {key!r}")
        entry.aliases = self._validate_aliases(key, aliases)
        self._save()
        return entry

    def update_hf_id(self, key: str, hf_id: str | None) -> ModelEntry:
        """Set or clear the canonical HuggingFace repo ID for a registered model."""
        entry = self._entries.get(key)
        if entry is None:
            raise ModelNotFoundError(f"No model with key {key!r}")
        cleaned = str(hf_id).strip() if hf_id is not None else ""
        entry.hf_id = cleaned or None
        self._save()
        return entry

    def update_remote_sources(
        self,
        key: str,
        remote_sources: dict[str, RemoteModelSource | dict | str | None],
    ) -> ModelEntry:
        """Replace the per-remote-backend source overrides for a registered model."""
        entry = self._entries.get(key)
        if entry is None:
            raise ModelNotFoundError(f"No model with key {key!r}")
        entry.remote_sources = _normalize_remote_sources(remote_sources)  # type: ignore[arg-type]
        self._save()
        return entry

    def delete(self, key: str) -> None:
        """Delete a model from the registry. Raises ModelNotFoundError if key missing."""
        if key not in self._entries:
            raise ModelNotFoundError(f"No model with key {key!r}")
        del self._entries[key]
        self._save()

    def resolve_merge_components(self, components: list[tuple[str, float]]) -> list[ModelEntry]:
        """Validate (key, weight) pairs structurally and return the resolved entries.

        Raises ModelMergeError on the first invalid component. No file access.
        """
        if len(components) < 2:
            raise ModelMergeError("A merge needs at least 2 models.")
        resolved: list[ModelEntry] = []
        for key, weight in components:
            comp = self._entries.get(key)
            if comp is None:
                raise ModelMergeError(f"No model with key {key!r}.")
            if comp.merge is not None:
                raise ModelMergeError(f"{comp.name!r} is itself a merge — nested merges are not supported.")
            if comp.base != "sana":
                raise ModelMergeError(f"{comp.name!r} is a {comp.base} model; only SANA models can be merged.")
            if weight <= 0:
                raise ModelMergeError(f"Weights must be positive (got {weight!r}).")
            resolved.append(comp)
        return resolved

    def add_merge(self, name: str, components: list[tuple[str, float]]) -> ModelEntry:
        """Create and register a merge model from (key, weight) pairs.

        The merge's base/source/source_type/hf_api_key are taken from the FIRST
        component (the base model the pipeline is loaded from).
        """
        resolved = self.resolve_merge_components(components)
        first = resolved[0]
        entry = ModelEntry(
            key=str(uuid.uuid4()),
            name=name,
            base="sana",
            source=first.source,
            source_type=first.source_type,
            hf_api_key=first.hf_api_key,
            quantization=None,
            use_compel=True,
            merge=[MergeComponent(key=comp.key, weight=weight) for comp, weight in zip(resolved, (w for _, w in components))],
        )
        return self.add(entry)

    # ------------------------------------------------------------------
    # Composed models (base pipeline + trained transformer file)
    # ------------------------------------------------------------------

    def validate_override_base(self, base: ModelEntry) -> None:
        """Structural check that `base` can back a composed model (diffusers-ui-dox).

        Same policy as merges: SANA only, and a merge entry cannot carry an
        override (merge and transformer_override are mutually exclusive).
        Raises ModelMergeError; no file access.
        """
        if base.base != "sana":
            raise ModelMergeError(
                f"{base.name!r} is a {base.base} model; only SANA models can be composed."
            )
        if base.merge is not None:
            raise ModelMergeError(
                f"{base.name!r} is itself a merge — a merge cannot carry a transformer override."
            )

    def register_override(self, name: str, base: ModelEntry, transformer_path: str) -> ModelEntry:
        """Create and register a composed model: base pipeline + trained transformer.

        The base entry's settings are COPIED onto the new entry (same pattern as
        add_merge taking the first component's source), so deleting the base from
        the registry afterwards does not orphan the composed model. Quantization
        is never copied: a plain fp state dict cannot load into a
        bitsandbytes-quantized module, so composed entries load unquantized.
        """
        self.validate_override_base(base)
        entry = ModelEntry(
            key=str(uuid.uuid4()),
            name=name,
            base=base.base,
            source=base.source,
            source_type=base.source_type,
            hf_api_key=base.hf_api_key,
            quantization=None,
            vae_tiling=base.vae_tiling,
            use_compel=base.use_compel,
            transformer_override=transformer_path,
        )
        return self.add(entry)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self._path.exists():
            raw = json.loads(self._path.read_text())
            self._entries = {k: ModelEntry(**v) for k, v in raw.items()}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps({k: asdict(v) for k, v in self._entries.items()}, indent=2)
        )

