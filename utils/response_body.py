"""HTTP response bodies read with an upper size limit.

A socket timeout bounds each wait, not how much a server may send: ``response.read()`` keeps
buffering for as long as the bytes arrive.
"""

from __future__ import annotations

import io
import json
import zlib
from gzip import GzipFile
from typing import Any

# Far above any real list or settings document (OpenRouter's whole model catalog is about 1 MB).
MAX_JSON_BODY_BYTES = 16 * 1024 * 1024


def read_limited(response: Any, limit: int = MAX_JSON_BODY_BYTES) -> bytes:
    """The body of an open response (or any binary reader); ``ValueError`` when it is longer than *limit*."""
    body = response.read(limit + 1)
    if len(body) > limit:
        raise ValueError(f"response body is larger than {limit} bytes")
    return body


def read_json_limited(response: Any, limit: int = MAX_JSON_BODY_BYTES, *, gzipped: bool = False) -> Any:
    """The JSON document in a response. *limit* also holds for the unpacked size of a gzip body.
    ``ValueError`` when the body is too long, is not valid gzip, or is not JSON."""
    body = read_limited(response, limit)
    if gzipped:
        try:
            body = read_limited(GzipFile(fileobj=io.BytesIO(body)), limit)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError(f"response body is not valid gzip: {exc}") from exc
    return json.loads(body.decode())
