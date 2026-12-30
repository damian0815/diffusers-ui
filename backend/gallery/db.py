from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    create_async_engine,
    AsyncSession,
    async_sessionmaker,
)
from sqlalchemy.orm import DeclarativeBase

from backend.config import settings


class Base(DeclarativeBase):
    pass


def _create_engine(db_url: str):
    """Create an async SQLAlchemy engine with SQLite concurrency pragmas attached."""
    eng = create_async_engine(db_url, echo=False)
    event.listen(eng.sync_engine, "connect", _sqlite_pragmas)
    return eng


def _sqlite_pragmas(dbapi_connection, connection_record):
    """Make the DB safe for concurrent access from worker + API.

    The worker writes status transitions (and the worker writes to the same
    DB file from the gallery recorder) while generations run; without these
    pragmas the rollback-journal lock means API reads/writes could block or
    hit "database is locked". WAL allows concurrent readers with a single
    writer; busy_timeout makes writers wait politely instead of failing.
    """
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()
    except Exception:
        pass  # in-memory / non-SQLite test engines — nothing to configure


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


async def switch_database(new_db_url: str) -> None:
    """Atomically switch ``engine`` and rebind ``AsyncSessionLocal`` to *new_db_url*.

    Validates and migrates the new database before swapping so a failure leaves
    the currently active database untouched. Rebinding ``AsyncSessionLocal`` in
    place ensures every module that imported it by reference sees the new DB.
    """
    global engine
    old_engine = engine
    new_engine = _create_engine(new_db_url)
    try:
        await _init_engine(new_engine)
    except Exception:
        await new_engine.dispose()
        raise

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

