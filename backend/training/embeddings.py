from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass
from pathlib import Path

from backend.config import settings

logger = logging.getLogger(__name__)


def _read_safetensors_header(path: Path) -> dict:
    """Read the JSON tensor metadata header of a .safetensors file without torch."""
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_bytes = f.read(header_len)
        if len(header_bytes) < header_len:
            raise ValueError(f"Truncated safetensors header: {path}")
    return json.loads(header_bytes.decode("utf-8"))


@dataclass
class EmbeddingEntry:
    name: str          # filename stem, e.g. "my_dog"
    token: str         # placeholder token, e.g. "<sks>"
    path: str          # absolute path
    num_vectors: int   # how many vectors (1 = single-vector TI)
    embedding_dim: int # 768 for SD1, 1024 for SDXL


class EmbeddingService:
    """Manages learned embedding files in embeddings_dir."""

    def __init__(self):
        self._embeddings: dict[str, EmbeddingEntry] = {}

    def scan(self):
        """Scan embeddings_dir and populate the index."""
        settings.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self._embeddings.clear()
        for path in settings.embeddings_dir.glob("*.safetensors"):
            try:
                header = _read_safetensors_header(path)
                tensor_keys = [k for k in header.keys() if k != "__metadata__"]
                if not tensor_keys:
                    continue
                token_name = tensor_keys[0]
                shape = header[token_name]["shape"]
                self._embeddings[path.stem] = EmbeddingEntry(
                    name=path.stem,
                    token=token_name,
                    path=str(path),
                    num_vectors=int(shape[0]),
                    embedding_dim=int(shape[1]) if len(shape) > 1 else 0,
                )
            except Exception as e:
                logger.warning(f"Failed to load embedding {path}: {e}")

    def all(self) -> list[EmbeddingEntry]:
        return list(self._embeddings.values())

    def get(self, name: str) -> EmbeddingEntry | None:
        return self._embeddings.get(name)

    def rescan(self):
        """Re-read embeddings_dir (e.g. after a training run saves a new file)."""
        self.scan()

    def delete(self, name: str) -> bool:
        entry = self._embeddings.pop(name, None)
        if entry:
            Path(entry.path).unlink(missing_ok=True)
            return True
        return False
