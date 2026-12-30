"""Stdlib-only parsing of service configuration from the environment.

Kept separate from image_service so it can be unit-tested in CI without
installing the FastAPI / OpenCV / YOLO stack.
"""

DEFAULT_CORE_FRACTION = 0.5

# The documented workflow opens index.html from disk (origin "null") and
# calls the API on 127.0.0.1:8000. Anything beyond that — e.g. hosting the
# static page elsewhere — must opt in via BIRD_CORS_ORIGINS.
DEFAULT_CORS_ORIGINS = ("null", "http://127.0.0.1:8000", "http://localhost:8000")


def parse_cors_origins(raw: str | None) -> list[str]:
    """Parse BIRD_CORS_ORIGINS (comma-separated); blank uses the defaults."""
    if raw is None or raw.strip() == "":
        return list(DEFAULT_CORS_ORIGINS)
    origins = [part.strip() for part in raw.split(",") if part.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def parse_core_fraction(raw: str | None) -> float:
    """Parse BIRD_CORE_FRACTION; raise ValueError with a clear message.

    Valid range is 0 < value <= 1 (see README). NaN and infinities are
    rejected by the range check.
    """
    if raw is None or raw.strip() == "":
        return DEFAULT_CORE_FRACTION
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            f"BIRD_CORE_FRACTION must be a number, got {raw!r}."
        ) from None
    if not 0 < value <= 1:
        raise ValueError(
            "BIRD_CORE_FRACTION must be greater than 0 and at most 1, "
            f"got {raw!r}."
        )
    return value
