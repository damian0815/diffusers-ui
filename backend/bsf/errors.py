"""Torch-free error classes for BSF explorer API and service."""
from __future__ import annotations

BUSY_DETAIL = "Queue worker is busy — pause the queue to use BSF exploration."


class BSFError(Exception):
    """Base for BSF service failures (mapped to HTTP codes in api/bsf.py)."""


class BSFBusyError(BSFError):
    """Queue worker owns the GPU right now (→ 409)."""


class BSFNotFoundError(BSFError):
    """Unknown run / block / thumbnail / model (→ 404)."""


class BSFInvalidError(BSFError):
    """Bad request or unusable run (→ 422)."""
