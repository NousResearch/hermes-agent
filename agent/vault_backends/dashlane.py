"""Dashlane logins as a vault backend (``dcli`` CLI).

``dcli`` has no session token: a locked vault takes the master password from
``DASHLANE_MASTER_PASSWORD`` in its child environment and re-derives its local
key from it, so the unlock keeps the password in Hermes' in-memory session
(``agent.vault_backends.unlock``) and hands it only to the dcli call that needs
it. A non-interactive device (``dcli devices register`` → its
``DASHLANE_SERVICE_DEVICE_KEYS``) skips the prompt entirely, like a 1Password
service account. List: ``dcli password --output json`` (one entry per
AUTHENTIFIANT item). Resolve: the same command filtered to the item id.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from agent.secret_sources.base import run_cli, scrub_ansi
from agent.vault_backends import unlock as _unlock
from agent.vault_backends.base import LoginBackend, UnlockRequired, run_with_secret_env
from agent.vault_store import VaultError, VaultItemMeta, normalize_origin

logger = logging.getLogger(__name__)

_TIMEOUT = 30.0
_ENV_KEEP = ("PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SystemRoot",
             "TMPDIR", "TMP", "TEMP", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_RUNTIME_DIR",
             "DBUS_SESSION_BUS_ADDRESS")


class DashlaneLoginBackend(LoginBackend):
    name = "dashlane"
    display_name = "Dashlane"
    prefix = "dl:"
    needs_unlock = True

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}
        from agent.secret_scope import get_secret
        env_name = str(self.cfg.get("service_device_keys_env") or "DASHLANE_SERVICE_DEVICE_KEYS")
        self._service_keys = get_secret(env_name, "") or ""

    def _dcli(self) -> Path:
        from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
        if (refused := run_elsewhere_refusal()) is not None:  # that backend writes the binary_path named here
            raise RuntimeError(refused)
        explicit = str(self.cfg.get("binary_path") or "")
        found = explicit or shutil.which("dcli")
        if not found:
            raise RuntimeError("Dashlane CLI (dcli) not found — install it or set vault.dashlane.binary_path")
        return Path(found)

    def _env(self, master: Optional[str]) -> dict[str, str]:
        env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
        env["NO_COLOR"] = "1"
        if self._service_keys:
            env["DASHLANE_SERVICE_DEVICE_KEYS"] = self._service_keys
        elif master:
            env["DASHLANE_MASTER_PASSWORD"] = master
        return env

    def is_unlocked(self) -> bool:
        return bool(self._service_keys) or _unlock.is_unlocked(self.name)

    def _logged_in(self) -> bool:
        """``dcli status`` never needs a secret and never prompts."""
        proc = run_cli([str(self._dcli()), "status"], env=self._env(None), timeout=_TIMEOUT, label="dcli",
                       timeout_message="dcli status timed out", stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
            raise RuntimeError(f"dcli status failed: {_error_text(proc) or 'unknown error'}")
        return "Logged in: Yes" in scrub_ansi(proc.stdout or "")

    def unlock(self, master_password: str) -> None:
        """Prove the master password decrypts the local vault, then keep it for this session."""
        generation = _unlock.begin_unlock(self.name)
        if not self._service_keys and not self._logged_in():
            raise RuntimeError("Dashlane CLI is not logged in — run `dcli sync` once in a terminal first")
        # The listing decrypts every login: a wrong master password cannot unwrap the local key and
        # fails with dcli's "mismatching signatures". The password travels only in the child's env.
        proc = run_with_secret_env([str(self._dcli()), "password", "--output", "json"],
                                   env=self._env(None), secret_env="DASHLANE_MASTER_PASSWORD",
                                   secret=master_password, timeout=_TIMEOUT, label="dcli")
        if proc.returncode != 0:
            raise RuntimeError(f"Dashlane unlock failed: {_error_text(proc) or 'no vault response'}")
        if not _unlock.store_session_token(self.name, master_password, generation):
            raise RuntimeError("Dashlane was locked while unlocking; try again")

    def _run(self, *args: str) -> str:
        master = None if self._service_keys else _unlock.get_session_token(self.name)
        if not self._service_keys and not master:
            raise UnlockRequired(self)
        proc = run_cli([str(self._dcli()), *args], env=self._env(master), timeout=_TIMEOUT, label="dcli",
                       timeout_message="dcli timed out", stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
            err = _error_text(proc)
            if not self._service_keys and _is_password_error(err):
                _unlock.lock(self.name)
                raise UnlockRequired(self)
            raise RuntimeError(f"dcli failed: {err[:200]}")
        return proc.stdout or ""

    def list_items(self) -> list[VaultItemMeta]:
        if not self.is_unlocked():
            return []
        raw = _json_payload(self._run("password", "--output", "json"))
        out: list[VaultItemMeta] = []
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict):
                continue
            item_id = str(item.get("id") or "").strip()
            origins = _origins([str(item.get("url") or "")])
            if not item_id or not origins:
                continue
            username = _identifier(item)
            out.append(VaultItemMeta(
                id=f"{self.prefix}{item_id}", kind="login",
                label=str(item.get("title") or "").strip() or origins[0],
                origin=origins[0], created_at=_created_at(item),
                identifier_type="username" if username else None, identifier=username,
                has_otp=bool(item.get("otpSecret") or item.get("otpUrl")),
                allowed_origins=_web_origins(origins)))
        return out

    def get_meta(self, handle: str) -> Optional[VaultItemMeta]:
        return next((m for m in self.list_items() if m.id == handle), None)

    def _item(self, handle: str) -> dict:
        """The vault entry a listed handle names; a handle no listing returned finds nothing."""
        item_id = handle[len(self.prefix):]
        raw = self._run("password", "--output", "json", f"id={item_id}")
        items = _json_payload(raw)
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict) and str(item.get("id") or "").strip() == item_id:
                return item
        raise RuntimeError("Dashlane login not found; list logins again")

    def resolve_password(self, handle: str) -> str:
        return str(self._item(handle).get("password") or "")

    def resolve_otp(self, handle: str) -> Optional[str]:
        # `--field otp --output console` prints just the current code; items without a seed error out.
        item_id = handle[len(self.prefix):]
        try:
            code = self._run("password", "--field", "otp", "--output", "console", f"id={item_id}").strip()
        except (UnlockRequired, RuntimeError):
            return None
        return code if code.isdigit() else None


def _error_text(proc: subprocess.CompletedProcess) -> str:
    """dcli logs some errors on stdout (winston) and its top-level catch on stderr."""
    text = scrub_ansi((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
    return text[:200]


def _json_payload(raw: str) -> object:
    """The JSON document dcli printed; its winston logger can put warn/info lines on stdout first."""
    text = (raw or "").strip() or "[]"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            if line.lstrip().startswith(("[", "{")):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    break
        raise RuntimeError("dcli returned invalid JSON") from None


def _is_password_error(err: str) -> bool:
    """dcli's wording when the held master password no longer decrypts the local vault."""
    low = err.lower()
    return any(s in low for s in ("mismatching signatures", "master password", "incorrect password"))


def _identifier(item: dict) -> Optional[str]:
    """Dashlane's own display order: email, then username/login, then the secondary login."""
    for key in ("email", "login", "secondaryLogin"):
        value = str(item.get(key) or "").strip()
        if value:
            return value
    return None


def _created_at(item: dict) -> str:
    return str(item.get("creationDatetime") or item.get("modificationDatetime") or item.get("lastBackupTime") or "")


def _origins(urls: list[str]) -> list[str]:
    """Normalized origins saved on the item; some Dashlane entries store a bare host."""
    out: list[str] = []
    for url in urls:
        url = url.strip()
        if not url:
            continue
        candidates = [url]
        if "://" not in url and not any(ch.isspace() for ch in url):
            candidates.append(f"https://{url}")
        for candidate in candidates:
            try:
                origin = normalize_origin(candidate)
            except (VaultError, ValueError):
                continue
            if origin not in out:
                out.append(origin)
            break
    return out


def _web_origins(origins: list[str]) -> tuple:
    """Fill targets are browser pages, so app URIs never widen the fill set; an app-only item
    keeps its single origin, as the other external managers do."""
    web = tuple(o for o in origins if o.startswith(("http://", "https://")))
    return web or (origins[0],)
