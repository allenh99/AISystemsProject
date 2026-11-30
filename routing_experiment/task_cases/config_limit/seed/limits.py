"""Resolve the active limit for a small configuration service."""


def resolve_limit(configured: int | None = None, override: int | None = None,
                  default: int = 12) -> int:
    """Return the active nonnegative limit."""
    value = configured or override or default
    if value < 0:
        raise ValueError("limit must be nonnegative")
    return value
