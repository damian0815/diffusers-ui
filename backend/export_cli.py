"""Export CLI — installed as the ``diffusers-ui-export`` console script
and runnable as ``python -m backend.export_cli``.

Creates a clean, portable zip archive of a diffusers-ui data directory:
  * Safely snapshots ``gallery.db`` using SQLite's online backup API so WAL
    frames are merged even if the server is running (no ``-wal``/``-shm``).
  * Includes ``images/`` (with ``images/thumbs/``), ``models.json``,
    ``loras.json``, ``loras/`` (unless ``--no-loras``), ``embeddings/``,
    ``sana_null_embeds/``, and ``batch_state.json`` via an explicit allowlist
    (never bundles ``.venv/`` or unrelated directories).
  * Stores already-compressed image/weight files with ``ZIP_STORED`` for speed
    and deflates SQLite/JSON/text files.
  * Reports any host-specific absolute paths in ``models.json`` or
    ``loras.json`` that may need attention on the target machine.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import zipfile

# File extensions that are already compressed; storing them avoids wasting CPU
# when archiving gigabytes of images or model weights.
_STORED_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".gif",
    ".safetensors",
    ".pt",
    ".pth",
    ".ckpt",
    ".bin",
    ".zip",
    ".gz",
    ".zst",
})

_EXPORT_FILES: tuple[str, ...] = (
    "models.json",
    "loras.json",
    "batch_state.json",
)

_EXPORT_DIRS: tuple[str, ...] = (
    "images",
    "embeddings",
    "sana_null_embeds",
)


@dataclass
class ExportResult:
    """Summary returned by :func:`export_data_dir`."""

    output_path: Path
    file_count: int
    archive_bytes: int
    warnings: list[str] = field(default_factory=list)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data_dir).expanduser().resolve()
    output_path = _resolve_output_path(args.output)

    try:
        result = export_data_dir(
            data_dir=data_dir,
            output_path=output_path,
            include_loras=not args.no_loras,
            force=args.force,
        )
    except (FileNotFoundError, FileExistsError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    size_mb = result.archive_bytes / (1024 * 1024)
    print(
        f"Exported {result.file_count} files ({size_mb:.1f} MiB) "
        f"to {result.output_path}"
    )
    for warning in result.warnings:
        print(f"Warning: {warning}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diffusers-ui-export",
        description=(
            "Create a clean, portable zip archive of a diffusers-ui data "
            "directory (safely snapshotting SQLite WAL state and images)."
        ),
    )
    parser.add_argument(
        "output",
        nargs="?",
        default=None,
        help=(
            "Output .zip file path (default: "
            "diffusers-ui-export-YYYYMMDD-HHMMSS.zip in the current directory)."
        ),
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("DIFFUSERS_UI_DATA_DIR", "."),
        help=(
            "Directory containing gallery.db, images/, models.json, etc. "
            "(env DIFFUSERS_UI_DATA_DIR, default: current directory)."
        ),
    )
    parser.add_argument(
        "--no-loras",
        action="store_true",
        help="Exclude the loras/ weight directory from the archive.",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser


def export_data_dir(
    data_dir: Path,
    output_path: Path,
    *,
    include_loras: bool = True,
    force: bool = False,
) -> ExportResult:
    """Create a zip archive of *data_dir* at *output_path*."""
    db_path = data_dir / "gallery.db"
    if not db_path.is_file():
        raise FileNotFoundError(
            f"No gallery.db found in {data_dir}. "
            "Pass --data-dir pointing to your diffusers-ui data directory."
        )
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output file already exists: {output_path} (pass --force to overwrite)."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    warnings = inspect_portability(data_dir, include_loras=include_loras)
    file_count = _write_archive(
        data_dir=data_dir,
        db_path=db_path,
        output_path=output_path,
        include_loras=include_loras,
    )
    return ExportResult(
        output_path=output_path,
        file_count=file_count,
        archive_bytes=output_path.stat().st_size,
        warnings=warnings,
    )


def inspect_portability(data_dir: Path, *, include_loras: bool = True) -> list[str]:
    """Return human-readable warnings for host-specific paths in config files."""
    warnings: list[str] = []
    warnings.extend(_inspect_models_json(data_dir))
    warnings.extend(_inspect_loras_json(data_dir, include_loras=include_loras))
    return warnings


def _resolve_output_path(raw_output: str | None) -> Path:
    if raw_output:
        return Path(raw_output).expanduser().resolve()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return (Path.cwd() / f"diffusers-ui-export-{stamp}.zip").resolve()


def _write_archive(
    *,
    data_dir: Path,
    db_path: Path,
    output_path: Path,
    include_loras: bool,
) -> int:
    """Write the zip archive atomically via a temporary DB snapshot."""
    output_resolved = output_path.resolve()
    dirs_to_export = list(_EXPORT_DIRS)
    if include_loras:
        dirs_to_export.append("loras")

    file_count = 0
    with tempfile.TemporaryDirectory(prefix="diffusers-ui-export-") as tmp_dir:
        snapshot_path = Path(tmp_dir) / "gallery.db"
        _snapshot_sqlite_db(db_path, snapshot_path)

        with zipfile.ZipFile(output_path, mode="w", allowZip64=True) as zf:
            zf.write(snapshot_path, arcname="gallery.db", compress_type=zipfile.ZIP_DEFLATED)
            file_count += 1

            for filename in _EXPORT_FILES:
                src = data_dir / filename
                if src.is_file() and src.resolve() != output_resolved:
                    zf.write(
                        src,
                        arcname=filename,
                        compress_type=_compression_for_path(src),
                    )
                    file_count += 1

            for dirname in dirs_to_export:
                src_dir = data_dir / dirname
                if not src_dir.is_dir():
                    continue
                file_count += _add_directory_to_zip(
                    zf,
                    src_dir=src_dir,
                    data_dir=data_dir,
                    skip_path=output_resolved,
                )

    return file_count


def _snapshot_sqlite_db(source_db: Path, dest_db: Path) -> None:
    """Safely copy *source_db* (merging WAL frames) via SQLite's backup API."""
    src_conn = sqlite3.connect(source_db, timeout=10.0)
    try:
        dst_conn = sqlite3.connect(dest_db)
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


def _add_directory_to_zip(
    zf: zipfile.ZipFile,
    *,
    src_dir: Path,
    data_dir: Path,
    skip_path: Path,
) -> int:
    added = 0
    for root, dirs, files in os.walk(src_dir):
        dirs.sort()
        files.sort()
        root_path = Path(root)
        for name in files:
            file_path = root_path / name
            if file_path.resolve() == skip_path:
                continue
            arcname = file_path.relative_to(data_dir).as_posix()
            zf.write(
                file_path,
                arcname=arcname,
                compress_type=_compression_for_path(file_path),
            )
            added += 1
    return added


def _compression_for_path(path: Path) -> int:
    if path.suffix.lower() in _STORED_EXTENSIONS:
        return zipfile.ZIP_STORED
    return zipfile.ZIP_DEFLATED


def _inspect_models_json(data_dir: Path) -> list[str]:
    models_path = data_dir / "models.json"
    if not models_path.is_file():
        return []
    try:
        entries = json.loads(models_path.read_text())
    except (OSError, json.JSONDecodeError):
        return []

    warnings: list[str] = []
    for entry in entries.values():
        if not isinstance(entry, dict):
            continue
        name = entry.get("name", "<unnamed>")
        if entry.get("source_type") == "local_path":
            source = entry.get("source")
            if source and not _is_within(Path(source), data_dir):
                warnings.append(
                    f"models.json: {name!r} uses external local_path {source!r} "
                    "(weights not included in zip)."
                )
        override = entry.get("transformer_override")
        if override and not _is_within(Path(override), data_dir):
            warnings.append(
                f"models.json: {name!r} uses external transformer_override {override!r} "
                "(weights not included in zip)."
            )
    return warnings


def _inspect_loras_json(data_dir: Path, *, include_loras: bool) -> list[str]:
    loras_path = data_dir / "loras.json"
    if not loras_path.is_file():
        return []
    try:
        entries = json.loads(loras_path.read_text())
    except (OSError, json.JSONDecodeError):
        return []

    inside_count = 0
    external_paths: list[str] = []
    for entry in entries.values():
        if not isinstance(entry, dict):
            continue
        raw_path = entry.get("path")
        if not raw_path:
            continue
        lora_path = Path(raw_path)
        if _is_within(lora_path, data_dir):
            inside_count += 1
        else:
            external_paths.append(raw_path)

    warnings: list[str] = []
    if inside_count:
        prefix = str(data_dir)
        extra = " (--no-loras was set, so weight files were omitted)" if not include_loras else ""
        warnings.append(
            f"loras.json: {inside_count} entry/entries store absolute paths under "
            f"{prefix!r}{extra}; update that prefix if you unzip to a different location."
        )
    if external_paths:
        warnings.append(
            f"loras.json: {len(external_paths)} entry/entries point outside {str(data_dir)!r} "
            "(weights not included in zip)."
        )
    return warnings


def _is_within(candidate: Path, parent: Path) -> bool:
    try:
        candidate.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    main()
