from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class SyncSource:
    url: str
    label: str = ""
    last_synced_at: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BoardPreview:
    remote_board_id: str
    board_name: str
    local_board_id: str | None
    will_create: bool
    total_images: int
    new_images: int
    existing_images: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SyncPreview:
    source_url: str
    total_boards: int
    new_boards: int
    total_images: int
    new_images: int
    existing_images: int
    boards: list[BoardPreview] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SyncErrorEntry:
    image_name: str
    board_name: str
    error: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SyncJobStatus:
    state: str = "idle"  # "idle" | "running" | "paused" | "completed" | "stopped" | "failed"
    source_url: str | None = None
    current_board: str | None = None
    total_boards: int = 0
    completed_boards: int = 0
    total_images: int = 0
    copied_images: int = 0
    skipped_images: int = 0
    failed_images: int = 0
    bytes_transferred: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    errors: list[SyncErrorEntry] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
