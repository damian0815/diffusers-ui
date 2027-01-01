from __future__ import annotations

import asyncio
from typing import Awaitable, Callable
from urllib.parse import quote, urlparse

import httpx

_RETRY_DELAYS_S = (0.5, 1.5)
_DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=30.0)


class SyncRemoteError(Exception):
    """Raised when communicating with the remote diffusers-ui instance fails."""


class SyncRemoteStatusError(SyncRemoteError):
    """Raised when the remote instance returns an unexpected HTTP status."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def normalize_source_url(raw: str) -> str:
    """Validate and normalize a remote diffusers-ui base URL.

    Requires http:// or https:// with a non-empty host; strips surrounding
    whitespace and trailing slashes.
    """
    if not isinstance(raw, str):
        raise ValueError("Source URL must be a string.")
    cleaned = raw.strip().rstrip("/")
    if not cleaned:
        raise ValueError("Source URL must not be empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported URL scheme {parsed.scheme!r}: only http:// and https:// are allowed."
        )
    if not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Source URL {raw!r} is missing a host.")

    return cleaned


class RemoteInstanceClient:
    """Thin async HTTP client for pulling boards and images from Source B."""

    def __init__(
        self,
        source_url: str,
        *,
        client: httpx.AsyncClient | None = None,
        retry_delays: tuple[float, ...] = _RETRY_DELAYS_S,
    ):
        self.source_url = normalize_source_url(source_url)
        self._external_client = client
        self._client: httpx.AsyncClient | None = client
        self._retry_delays = retry_delays

    async def __aenter__(self) -> RemoteInstanceClient:
        if self._external_client is None:
            self._client = httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._external_client is None and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def list_boards(self) -> list[dict]:
        """Fetch GET /api/v1/boards/ from Source B."""
        data = await self._get_json("/api/v1/boards/")
        if not isinstance(data, list):
            raise SyncRemoteError(
                f"Unexpected response from {self.source_url}/api/v1/boards/: expected a JSON list."
            )
        return data

    async def iter_board_images(
        self,
        board_id: str,
        page_size: int = 200,
        *,
        on_page: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> list[dict]:
        """Paginate GET /api/v1/images/ for a single remote board."""
        collected: list[dict] = []
        offset = 0
        while True:
            data = await self._get_json(
                "/api/v1/images/",
                params={
                    "board_id": board_id,
                    "offset": offset,
                    "limit": page_size,
                    "sort_by": "created_at",
                    "sort_dir": "asc",
                },
            )
            if not isinstance(data, dict) or not isinstance(data.get("items"), list):
                raise SyncRemoteError(
                    f"Unexpected response from {self.source_url}/api/v1/images/: missing 'items' list."
                )
            items = data["items"]
            total = int(data.get("total", len(items)))
            collected.extend(items)
            if on_page is not None:
                await on_page(len(collected), total)
            if not items or offset + len(items) >= total:
                break
            offset += len(items)
        return collected

    async def load_image_metadata(self, item: dict) -> dict:
        """Return full metadata for an item (already loaded by iter_board_images)."""
        return item

    async def download_image(self, image_name: str) -> bytes:
        """Download raw image bytes from GET /api/v1/images/i/{image_name}/full.

        Retries transient transport errors and 5xx responses with backoff.
        Does not retry 4xx responses (e.g. 404).
        """
        encoded = quote(image_name, safe="")
        url = f"{self.source_url}/api/v1/images/i/{encoded}/full"
        client = self._require_client()

        attempts = len(self._retry_delays) + 1
        last_exc: SyncRemoteError | None = None
        for attempt in range(attempts):
            try:
                response = await client.get(url)
                if response.status_code >= 500:
                    raise SyncRemoteStatusError(
                        response.status_code,
                        f"Remote returned HTTP {response.status_code} for {url}",
                    )
                if response.status_code >= 400:
                    raise SyncRemoteStatusError(
                        response.status_code,
                        f"Remote returned HTTP {response.status_code} for {url}",
                    )
                return response.content
            except SyncRemoteStatusError as exc:
                if exc.status_code < 500:
                    raise
                last_exc = exc
            except (httpx.ConnectError, httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = SyncRemoteError(f"Network error fetching {url}: {exc}")

            if attempt < len(self._retry_delays):
                await asyncio.sleep(self._retry_delays[attempt])

        assert last_exc is not None
        raise last_exc

    async def _get_json(self, path: str, params: dict | None = None):
        url = f"{self.source_url}{path}"
        client = self._require_client()
        try:
            response = await client.get(url, params=params)
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise SyncRemoteError(f"Could not connect to {self.source_url}: {exc}") from exc
        except httpx.TimeoutException as exc:
            raise SyncRemoteError(f"Request to {url} timed out: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            raise SyncRemoteStatusError(
                exc.response.status_code,
                f"Remote returned HTTP {exc.response.status_code} for {url}",
            ) from exc
        except httpx.HTTPError as exc:
            raise SyncRemoteError(f"HTTP error talking to {url}: {exc}") from exc

        try:
            return response.json()
        except ValueError as exc:
            raise SyncRemoteError(f"Invalid JSON returned by {url}: {exc}") from exc

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError(
                "RemoteInstanceClient must be used inside 'async with' or given an httpx.AsyncClient."
            )
        return self._client
