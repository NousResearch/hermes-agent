"""HTTP síncrono compartilhado pelos adapters que precisam de bytes/arquivos.

Para JSON simples, prefira `mcp_brasil._shared.http_client.http_get`. Este
módulo cobre downloads e páginas HTML/CSV com o mesmo timeout e a mesma
política de retry do upstream (`MCP_BRASIL_HTTP_TIMEOUT` e
`MCP_BRASIL_HTTP_MAX_RETRIES`), um User-Agent único e gravação atômica.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

USER_AGENT = "Hermes-MCP-Brasil/1.0"
DEFAULT_TIMEOUT = float(os.environ.get("MCP_BRASIL_HTTP_TIMEOUT", "25") or 25)
MAX_RETRIES = int(os.environ.get("MCP_BRASIL_HTTP_MAX_RETRIES", "1") or 1)
_RETRYABLE = {429, 500, 502, 503, 504}


def _request(url: str, headers: dict[str, str] | None) -> Request:
    return Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})


def _with_retry(action, retries: int | None):
    attempts = (MAX_RETRIES if retries is None else retries) + 1
    for attempt in range(attempts):
        try:
            return action()
        except HTTPError as exc:
            if exc.code not in _RETRYABLE or attempt == attempts - 1:
                raise
        except (URLError, TimeoutError):
            if attempt == attempts - 1:
                raise
        time.sleep(min(2 ** attempt, 4))
    raise RuntimeError("unreachable")


def get_bytes(
    url: str, *, timeout: float | None = None, headers: dict[str, str] | None = None,
    max_bytes: int | None = None, retries: int | None = None,
) -> bytes:
    """GET com retry; `max_bytes` protege contra respostas maiores que o esperado."""
    def action() -> bytes:
        with urlopen(_request(url, headers), timeout=timeout or DEFAULT_TIMEOUT) as response:
            length = int(response.headers.get("Content-Length") or 0)
            if max_bytes and length > max_bytes:
                raise ValueError(f"resposta de {length} bytes excede o limite local de {max_bytes} bytes")
            payload = response.read(max_bytes + 1 if max_bytes else -1)
        if max_bytes and len(payload) > max_bytes:
            raise ValueError(f"resposta excede o limite local de {max_bytes} bytes")
        return payload
    return _with_retry(action, retries)


def get_text(url: str, *, encoding: str = "utf-8", **kwargs) -> str:
    return get_bytes(url, **kwargs).decode(encoding, errors="replace")


def get_json(url: str, **kwargs):
    headers = {"Accept": "application/json", **(kwargs.pop("headers", None) or {})}
    return json.loads(get_bytes(url, headers=headers, **kwargs))


def download(
    url: str, destination: Path, *, timeout: float, min_bytes: int = 0,
    max_bytes: int | None = None, headers: dict[str, str] | None = None,
) -> Path:
    """Baixa para `destination` de forma atômica (arquivo .part + rename)."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    def action() -> Path:
        temp_path = None
        try:
            with urlopen(_request(url, headers), timeout=timeout) as response:
                length = int(response.headers.get("Content-Length") or 0)
                if max_bytes and length > max_bytes:
                    raise ValueError(f"arquivo de {length} bytes excede o limite local de {max_bytes} bytes")
                if length and length < min_bytes:
                    raise RuntimeError("o arquivo recebido é menor que o esperado para esta base")
                with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as target:
                    temp_path = Path(target.name)
                    while chunk := response.read(1024 * 1024):
                        target.write(chunk)
            if temp_path.stat().st_size < min_bytes:
                raise RuntimeError("download incompleto")
            os.replace(temp_path, destination)
            temp_path = None
            return destination
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
    return _with_retry(action, None)


async def aget_bytes(url: str, **kwargs) -> bytes:
    return await asyncio.to_thread(get_bytes, url, **kwargs)


async def aget_text(url: str, **kwargs) -> str:
    return await asyncio.to_thread(get_text, url, **kwargs)


async def aget_json(url: str, **kwargs):
    return await asyncio.to_thread(get_json, url, **kwargs)
