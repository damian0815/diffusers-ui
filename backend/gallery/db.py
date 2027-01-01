import asyncio
import logging
from pathlib import Path
import sqlite3

from sqlalchemy import event, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import (
    create_async_engine,
    AsyncSession,
    async_sessionmaker,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import AsyncAdaptedQueuePool

from backend.config import settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def _make_sqlite_pragmas(*, use_wal: bool = True):
    busy_ms = 5000 if use_wal else 30000

    def _sqlite_pragmas(dbapi_connection, connection_record):
        """Make the DB safe for concurrent access from worker + API.

        Uses WAL on local filesystems for concurrent readers + writer, and falls
        back to DELETE journal mode when WAL is unsupported (e.g. SMB/NFS mounts).
        """
        cursor = None
        try:
            cursor = dbapi_connection.cursor()
            cursor.execute(f"PRAGMA busy_timeout={busy_ms}")
            cursor.execute(
                "PRAGMA journal_mode=WAL" if use_wal else "PRAGMA journal_mode=DELETE"
            )
            cursor.execute("PRAGMA synchronous=NORMAL")
        except Exception:
            pass  # in-memory / non-SQLite test engines or restricted mounts
        finally:
            if cursor is not None:
                try:
                    cursor.close()
                except Exception:
                    pass

    return _sqlite_pragmas


def _create_engine(db_url: str | URL, *, use_wal: bool = True):
    """Create an async SQLAlchemy engine with SQLite concurrency pragmas attached.

    When ``use_wal=False`` (e.g. SMB/NFS network mounts), uses a single-connection
    ``AsyncAdaptedQueuePool`` so concurrent requests serialize cleanly in asyncio
    instead of contending on SMB/NFS POSIX file locks.
    """
    kwargs: dict = {"echo": False}
    if not use_wal:
        kwargs.update(
            poolclass=AsyncAdaptedQueuePool,
            pool_size=1,
            max_overflow=0,
            pool_timeout=120.0,
            connect_args={"timeout": 30.0},
        )
    eng = create_async_engine(db_url, **kwargs)
    event.listen(eng.sync_engine, "connect", _make_sqlite_pragmas(use_wal=use_wal))
    return eng


engine = _create_engine(settings.db_url)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


def _column_names(conn, table: str) -> set[str]:
    """Return the column names of *table*, reading fresh via PRAGMA so schema
    changes made earlier in this transaction (e.g. RENAME COLUMN) are visible."""
    rows = conn.execute(text(f"PRAGMA table_info({table})"))
    return {row[1] for row in rows}


def _apply_inline_migrations(conn) -> None:
    """Idempotent schema additions introduced after the initial release."""
    from sqlalchemy import inspect
    inspector = inspect(conn)
    tables = inspector.get_table_names()
    if "images" in tables:
        existing = _column_names(conn, "images")
        # Rename the legacy gen_seq column (submission serial number) to
        # request_serial_number. SQLite supports RENAME COLUMN since 3.25.
        if "gen_seq" in existing and "request_serial_number" not in existing:
            conn.execute(text("ALTER TABLE images RENAME COLUMN gen_seq TO request_serial_number"))
            existing = _column_names(conn, "images")
        if "request_serial_number" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN request_serial_number INTEGER"))
        if "prediction_type" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN prediction_type VARCHAR DEFAULT 'default'"))
        for col, coltype in [
            ("source_image", "VARCHAR"),
            ("source_width", "INTEGER"),
            ("source_height", "INTEGER"),
            ("strength", "FLOAT DEFAULT 0.75"),
            ("crop_left", "FLOAT DEFAULT 0.0"),
            ("crop_top", "FLOAT DEFAULT 0.0"),
            ("crop_width", "FLOAT DEFAULT 0.0"),
            ("crop_height", "FLOAT DEFAULT 0.0"),
        ]:
            if col not in existing:
                conn.execute(text(f"ALTER TABLE images ADD COLUMN {col} {coltype}"))
        # Add lora_keys and lora_strengths columns
        if "lora_keys" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN lora_keys TEXT"))
            conn.execute(text("ALTER TABLE images ADD COLUMN lora_strengths TEXT"))
        # Extra reference images for multi-reference edits (diffusers-ui-2xi.5),
        # JSON-encoded like lora_keys.
        if "reference_images" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN reference_images TEXT"))
        # Explicit bookmark flag (independent of starred)
        if "bookmarked" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN bookmarked BOOLEAN DEFAULT 0"))
        # Per-generation CFG null choice (SANA trained y_embedding vs "")
        if "null_conditioning" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN null_conditioning VARCHAR DEFAULT 'trained'"))
        # NAG hyper-parameters (diffusers-ui-cx3) — recorded only when NAG ran.
        if "nag_scale" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN nag_scale FLOAT"))
        if "nag_tau" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN nag_tau FLOAT"))
        if "nag_alpha" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN nag_alpha FLOAT"))
        # Video generation metadata (diffusers-ui-dok.1)
        if "media_type" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN media_type VARCHAR DEFAULT 'image'"))
        if "num_frames" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN num_frames INTEGER"))
        if "fps" not in existing:
            conn.execute(text("ALTER TABLE images ADD COLUMN fps INTEGER"))
    if "galleries" in tables:
        existing = _column_names(conn, "galleries")
        # Implicit "last viewed" bookmark pointer per board
        if "last_image_name" not in existing:
            conn.execute(text("ALTER TABLE galleries ADD COLUMN last_image_name VARCHAR"))
    if "queue_items" in tables:
        existing = _column_names(conn, "queue_items")
        if "board_id" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN board_id VARCHAR"))
        if "prediction_type" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN prediction_type VARCHAR NOT NULL DEFAULT 'default'"))
        if "lora_keys" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN lora_keys TEXT"))
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN lora_strengths TEXT"))
        if "priority" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN priority BOOLEAN NOT NULL DEFAULT 0"))
        if "priority_value" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN priority_value INTEGER NOT NULL DEFAULT 1"))
        # Per-generation CFG null choice (diffusers-ui-gs7)
        if "null_conditioning" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN null_conditioning VARCHAR NOT NULL DEFAULT 'trained'"))
        # NAG hyper-parameters (diffusers-ui-cx3) — persisted per queued item so
        # a restart restores the request exactly as submitted.
        if "nag_scale" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN nag_scale FLOAT NOT NULL DEFAULT 3.0"))
        if "nag_tau" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN nag_tau FLOAT NOT NULL DEFAULT 2.5"))
        if "nag_alpha" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN nag_alpha FLOAT NOT NULL DEFAULT 0.25"))
        # Video generation parameters (diffusers-ui-dok.1)
        if "num_frames" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN num_frames INTEGER"))
        if "fps" not in existing:
            conn.execute(text("ALTER TABLE queue_items ADD COLUMN fps INTEGER"))


async def _init_engine(target_engine) -> None:
    """Create all tables and apply inline migrations on *target_engine*."""
    # Import all models so their metadata is registered before create_all
    import backend.gallery.models  # noqa: F401
    import backend.queue.models    # noqa: F401
    import backend.training.models  # noqa: F401
    import backend.ranking.models  # noqa: F401
    async with target_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_apply_inline_migrations)


async def init_db() -> None:
    """Create all tables. Called once at startup."""
    await _init_engine(engine)


def _convert_wal_to_delete_sync(db_path: str) -> None:
    """Convert a WAL-mode SQLite file to DELETE journal mode without ``-shm``.

    On SMB/NFS mounts, SQLite refuses to open a DB whose header is in WAL mode
    (bytes 18..19 == 2, 2) because ``-shm`` mmap locking is unsupported.
    ``PRAGMA locking_mode=EXCLUSIVE`` lets SQLite open a WAL DB without ``-shm``
    so ``PRAGMA journal_mode=DELETE`` can cleanly checkpoint and rewrite the
    header to legacy rollback mode.
    """
    path = Path(db_path)
    if not path.is_file():
        return
    con = sqlite3.connect(str(path))
    try:
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("PRAGMA locking_mode=EXCLUSIVE")
        con.execute("PRAGMA journal_mode=DELETE")
    finally:
        con.close()


async def switch_database(new_db_url: str | URL) -> None:
    """Atomically switch ``engine`` and rebind ``AsyncSessionLocal`` to *new_db_url*.

    Validates and migrates the new database before swapping so a failure leaves
    the currently active database untouched. Automatically falls back from WAL
    to DELETE journal mode (converting existing WAL headers via EXCLUSIVE
    locking mode) when WAL fails (e.g. on SMB/NFS network mounts).
    Rebinding ``AsyncSessionLocal`` in place ensures every module that imported
    it by reference sees the new DB.
    """
    global engine
    old_engine = engine
    target_label = new_db_url.database if isinstance(new_db_url, URL) else str(new_db_url)

    new_engine = _create_engine(new_db_url, use_wal=True)
    fallback_reason: str | None = None
    try:
        await _init_engine(new_engine)
        if target_label and target_label != ":memory:":
            async with new_engine.connect() as conn:
                jm = (await conn.execute(text("PRAGMA journal_mode"))).scalar()
            if str(jm or "").lower() != "wal":
                fallback_reason = f"journal_mode remained {jm!r} instead of 'wal'"
    except OperationalError as first_exc:
        fallback_reason = str(first_exc)
    except Exception:
        await new_engine.dispose()
        raise

    if fallback_reason is not None:
        await new_engine.dispose()
        logger.warning(
            "SQLite WAL unavailable for %s (%s) — using single-connection pool with journal_mode=DELETE",
            target_label,
            fallback_reason,
        )
        if target_label and target_label != ":memory:":
            try:
                await asyncio.to_thread(_convert_wal_to_delete_sync, target_label)
            except Exception as conv_exc:
                logger.warning(
                    "Could not convert %s from WAL to DELETE before retry: %s",
                    target_label,
                    conv_exc,
                )
        new_engine = _create_engine(new_db_url, use_wal=False)
        try:
            await _init_engine(new_engine)
        except Exception as second_exc:
            await new_engine.dispose()
            raise RuntimeError(
                f"Could not open SQLite database at {target_label!r}: {second_exc}"
            ) from second_exc

    engine = new_engine
    AsyncSessionLocal.configure(bind=new_engine)
    await old_engine.dispose()


async def get_session() -> AsyncSession:
    """FastAPI dependency. Yields a session and commits/rolls back."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

