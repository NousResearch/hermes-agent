from __future__ import annotations

import importlib
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

from hermes_constants import get_hermes_home
from tools.mcp.models import ServerSpec

logger = logging.getLogger("tools.mcp.auth.store")

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _load_keyring() -> Any | None:
    try:
        return importlib.import_module("keyring")
    except ImportError:
        return None


def _safe_server_filename(server_name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", server_name.strip()).strip("._")
    return cleaned or "server"


def _atomic_write_0600(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(path.parent, 0o700)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        if os.name == "posix":
            os.chmod(path, 0o600)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, kw_only=True, slots=True)
class OAuthRecord:
    access_token: str = field(repr=False)
    token_type: str = "Bearer"
    refresh_token: str | None = field(default=None, repr=False)
    expires_in: int | None = None
    expires_at: float | None = None
    scope: str | None = None
    issuer: str = ""
    client_id: str = ""

    def to_disk_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "access_token": self.access_token,
            "token_type": self.token_type,
        }
        if self.refresh_token is not None:
            payload["refresh_token"] = self.refresh_token
        if self.expires_in is not None:
            payload["expires_in"] = self.expires_in
        if self.expires_at is not None:
            payload["expires_at"] = self.expires_at
        if self.scope is not None:
            payload["scope"] = self.scope
        if self.issuer:
            payload["issuer"] = self.issuer
        if self.client_id:
            payload["client_id"] = self.client_id
        return payload

    @classmethod
    def from_disk_dict(cls, data: Mapping[str, Any]) -> OAuthRecord | None:
        access = data.get("access_token")
        if not isinstance(access, str) or not access:
            return None
        return cls(
            access_token=access,
            token_type=str(data.get("token_type") or "Bearer"),
            refresh_token=data.get("refresh_token") if isinstance(data.get("refresh_token"), str) else None,
            expires_in=int(data["expires_in"]) if isinstance(data.get("expires_in"), (int, float)) else None,
            expires_at=float(data["expires_at"]) if isinstance(data.get("expires_at"), (int, float)) else None,
            scope=str(data["scope"]) if data.get("scope") is not None else None,
            issuer=str(data.get("issuer") or ""),
            client_id=str(data.get("client_id") or ""),
        )


class CredentialStore(Protocol):
    def tokens_dir(self) -> Path: ...
    def lock_path(self, server_name: str) -> Path: ...
    def get_oauth(self, server_name: str) -> OAuthRecord | None: ...
    def put_oauth(self, server_name: str, record: OAuthRecord) -> None: ...
    def cas_delete_oauth(self, server_name: str, *, expected_access_token: str) -> bool: ...
    def delete_oauth(self, server_name: str) -> None: ...
    def resolve_static_headers(self, spec: ServerSpec) -> dict[str, str]: ...


class FileCredentialStore:
    def __init__(self, hermes_home: Path | None = None) -> None:
        self._home = Path(hermes_home) if hermes_home is not None else None

    def tokens_dir(self) -> Path:
        base = self._home if self._home is not None else get_hermes_home()
        return base / "mcp-tokens"

    def _path(self, server_name: str, suffix: str) -> Path:
        return self.tokens_dir() / f"{_safe_server_filename(server_name)}{suffix}"

    def lock_path(self, server_name: str) -> Path:
        return self._path(server_name, ".lock")

    def get_oauth(self, server_name: str) -> OAuthRecord | None:
        path = self._path(server_name, ".json")
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        return OAuthRecord.from_disk_dict(raw)

    def put_oauth(self, server_name: str, record: OAuthRecord) -> None:
        path = self._path(server_name, ".json")
        _atomic_write_0600(path, json.dumps(record.to_disk_dict(), indent=2))

    def cas_delete_oauth(self, server_name: str, *, expected_access_token: str) -> bool:
        current = self.get_oauth(server_name)
        if current is None or current.access_token != expected_access_token:
            return False
        self._path(server_name, ".json").unlink(missing_ok=True)
        return True

    def delete_oauth(self, server_name: str) -> None:
        for suffix in (".json", ".client.json", ".client.json.bak", ".meta.json", ".cimd-off", ".lock"):
            self._path(server_name, suffix).unlink(missing_ok=True)

    def resolve_static_headers(self, spec: ServerSpec) -> dict[str, str]:
        return {str(k): str(v) for k, v in spec.raw_headers.items() if v is not None}


class KeyringCredentialStore(FileCredentialStore):
    _SERVICE = "hermes-mcp-oauth"

    def __init__(self, hermes_home: Path | None = None) -> None:
        super().__init__(hermes_home=hermes_home)

    def _keyring_key(self, server_name: str) -> str:
        return f"{self.tokens_dir().resolve()}::{_safe_server_filename(server_name)}"

    def get_oauth(self, server_name: str) -> OAuthRecord | None:
        kr = _load_keyring()
        if kr is not None:
            try:
                blob = kr.get_password(self._SERVICE, self._keyring_key(server_name))
                if blob:
                    parsed = json.loads(blob)
                    if isinstance(parsed, dict):
                        rec = OAuthRecord.from_disk_dict(parsed)
                        if rec is not None:
                            return rec
            except (OSError, ValueError, RuntimeError):
                logger.warning("Keyring read failed for MCP server '%s'; falling back to file", server_name, exc_info=True)
        return super().get_oauth(server_name)

    def put_oauth(self, server_name: str, record: OAuthRecord) -> None:
        kr = _load_keyring()
        if kr is not None:
            try:
                kr.set_password(self._SERVICE, self._keyring_key(server_name), json.dumps(record.to_disk_dict()))
                return
            except (OSError, RuntimeError):
                logger.warning("Keyring write failed for MCP server '%s'; falling back to file", server_name, exc_info=True)
        super().put_oauth(server_name, record)

    def cas_delete_oauth(self, server_name: str, *, expected_access_token: str) -> bool:
        current = self.get_oauth(server_name)
        if current is None or current.access_token != expected_access_token:
            return False
        kr = _load_keyring()
        if kr is not None:
            try:
                kr.delete_password(self._SERVICE, self._keyring_key(server_name))
            except (OSError, RuntimeError):
                logger.warning("Keyring delete failed for MCP server '%s'", server_name, exc_info=True)
        super().cas_delete_oauth(server_name, expected_access_token=expected_access_token)
        return True
