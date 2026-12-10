"""Bitwarden Password Manager logins as a vault backend (``bw`` CLI).

This is the personal/org *password* vault (``bw``), distinct from the
Bitwarden Secrets Manager (``bws``) source that hydrates API keys at startup.
Unlock: ``bw unlock --raw --passwordenv VAR`` (the CLI rejects a piped password) mints a
``BW_SESSION`` token. List: ``bw list items`` filtered to type=1 (login) with
a URI. Resolve: ``bw get password <id>``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from agent.secret_sources.base import run_cli, scrub_ansi
from agent.vault_backends import unlock as _unlock
from agent.vault_backends.base import LoginBackend, UnlockRequired, run_with_secret_env
from agent.vault_store import VaultItemMeta, get_vault_store, normalize_origin, scrub_secret_from_text

logger = logging.getLogger(__name__)

_TIMEOUT = 30.0
_PERSISTED_SESSION_TTL_S_DEFAULT = 8 * 60 * 60
_PERSISTED_SESSION_TTL_S_MAX = 24 * 60 * 60
_ENV_KEEP = ("PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SystemRoot",
             "TMPDIR", "TMP", "TEMP", "XDG_CONFIG_HOME", "BITWARDENCLI_APPDATA_DIR")


class BitwardenLoginBackend(LoginBackend):
    name = "bitwarden"
    display_name = "Bitwarden"
    prefix = "bw:"
    needs_unlock = True

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}

    def _bw(self) -> Path:
        from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
        if (refused := run_elsewhere_refusal()) is not None:  # that backend writes the binary_path named here
            raise RuntimeError(refused)
        explicit = str(self.cfg.get("binary_path") or "")
        found = explicit or shutil.which("bw")
        if not found:
            raise RuntimeError("Bitwarden CLI (bw) not found — install it or set vault.bitwarden.binary_path")
        return Path(found)

    def _env(self, session_token: Optional[str]) -> dict[str, str]:
        env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
        env["NO_COLOR"] = "1"
        if session_token:
            env["BW_SESSION"] = session_token
        return env

    def is_unlocked(self) -> bool:
        return _unlock.is_unlocked(self.name) or self._restore_persisted_session()

    def _session_ttl_s(self) -> int:
        try:
            ttl = int(self.cfg.get("session_ttl_s", _PERSISTED_SESSION_TTL_S_DEFAULT))
        except (TypeError, ValueError):
            ttl = _PERSISTED_SESSION_TTL_S_DEFAULT
        return max(60, min(ttl, _PERSISTED_SESSION_TTL_S_MAX))

    def _restore_persisted_session(self) -> bool:
        if _unlock.is_unlocked(self.name):
            return True
        try:
            store = get_vault_store()
            session = store.load_external_session(self.name)
        except Exception:  # health: allow BLE001 -- unreadable encrypted vault must fail closed without exposing a token
            # Missing/unreadable local vault means no usable cross-process session.
            return False
        if session is None:
            return False
        token = session.token
        try:
            invalid = False
            # The guard is the restore→memory handshake: another process's Lock either wins before
            # status/commit (no local token) or serializes after this atomic validation + commit.
            with store.external_session_epoch_guard(self.name, session.epoch) as current:
                if not current:
                    return False
                # Never advertise a restored BW_SESSION as unlocked until the Bitwarden CLI accepts it.
                # `bw status` emits status metadata only; its stdout is deliberately discarded.
                proc = run_cli([str(self._bw()), "status", "--nointeraction"], env=self._env(token), timeout=_TIMEOUT,
                               label="bw", timeout_message="bw timed out", stdin=subprocess.DEVNULL)
                if proc.returncode != 0:
                    invalid = True
                else:
                    generation = _unlock.begin_unlock(self.name)
                    return _unlock.store_session_token(self.name, token, generation, persistent_epoch=session.epoch)
            if invalid:
                store.revoke_external_session(self.name, expected_epoch=session.epoch)
            return False
        except Exception:  # health: allow BLE001 -- validation/revocation failures must fail closed without token output
            try:
                store.revoke_external_session(self.name, expected_epoch=session.epoch)
            except Exception:  # health: allow BLE001,S110 -- conditional revocation failure must still fail closed
                pass
            return False
        finally:
            del token

    def _persist_session(self, token: str, generation: int, persistence_epoch: Optional[int]) -> bool:
        # A gateway-owned masked prompt remains deliberately process/session scoped: its owner teardown
        # must continue to drop it. The explicit terminal bootstrap has no gateway session and is the
        # only path that creates the cross-process bridge for Discord/API callers.
        if _unlock.get_current_session_id() is not None:
            return _unlock.store_session_token(self.name, token, generation)
        assert persistence_epoch is not None
        # The manager token is now written only into the local vault ciphertext. A Lock that races
        # persistence fences the write with its generation and actively removes the record.
        try:
            persisted = get_vault_store().store_external_session(
                self.name, token, expected_epoch=persistence_epoch, ttl_s=self._session_ttl_s()
            )
        except Exception as exc:
            _unlock.lock(self.name)
            raise RuntimeError("Bitwarden session could not be stored in the encrypted local vault") from exc
        if not persisted:
            return False
        if _unlock.store_session_token(self.name, token, generation, persistent_epoch=persistence_epoch):
            return True
        get_vault_store().revoke_external_session(self.name, expected_epoch=persistence_epoch)
        return False

    def unlock(self, master_password: str) -> None:
        # bw refuses a piped password ("Master password is required"); its non-interactive contract is
        # --passwordenv: the variable exists only in the child's environment, never in argv or ours.
        generation = _unlock.begin_unlock(self.name)
        persistence_epoch: Optional[int] = None
        if _unlock.get_current_session_id() is None:
            try:
                persistence_epoch = get_vault_store().external_session_epoch(self.name)
            except Exception as exc:
                raise RuntimeError("Bitwarden encrypted local vault is unavailable; refusing persistent bootstrap") from exc
        proc = run_with_secret_env([str(self._bw()), "unlock", "--raw", "--nointeraction", "--passwordenv", "HERMES_BW_MASTER"],
                                   env=self._env(None), secret_env="HERMES_BW_MASTER", secret=master_password,
                                   timeout=_TIMEOUT, label="bw")
        token = (proc.stdout or "").strip()
        if proc.returncode != 0 or not token:
            err = scrub_secret_from_text(scrub_ansi(proc.stderr or ""), {"session_token": token}).strip()[:200]
            if "not logged in" in err.lower():
                err = "not logged in — run `bw login` once in a terminal first"
            raise RuntimeError(f"Bitwarden unlock failed: {err or 'no session key'}")
        if not self._persist_session(token, generation, persistence_epoch):
            raise RuntimeError("Bitwarden was locked while unlocking; try again")

    def _run(self, *args: str) -> str:
        binding = _unlock.get_session_token_binding(self.name)
        if not binding:
            self._restore_persisted_session()
            binding = _unlock.get_session_token_binding(self.name)
        if not binding:
            raise UnlockRequired(self)
        token, persistent_epoch = binding
        if persistent_epoch is None:
            proc = self._run_with_token(token, *args)
        else:
            try:
                with get_vault_store().external_session_epoch_guard(self.name, persistent_epoch) as current:
                    if not current:
                        _unlock.drop_session_token(self.name)
                        raise UnlockRequired(self)
                    proc = self._run_with_token(token, *args)
            except UnlockRequired:
                raise
            except Exception:  # health: allow BLE001 -- inaccessible epoch store must refuse before manager use
                _unlock.drop_session_token(self.name)
                raise UnlockRequired(self)
        del token
        if proc.returncode != 0:
            err = scrub_secret_from_text(scrub_ansi(proc.stderr or ""), {"session_token": binding[0]})
            if "locked" in err.lower() or "session" in err.lower():
                _unlock.lock(self.name)
                raise UnlockRequired(self)
            raise RuntimeError(f"bw failed: {err[:200]}")
        return proc.stdout or ""

    def _run_with_token(self, token: str, *args: str):
        """One `bw` subprocess; callers hold the persisted-epoch guard when the token has one."""
        try:
            return run_cli([str(self._bw()), *args, "--nointeraction"], env=self._env(token), timeout=_TIMEOUT,
                           label="bw", timeout_message="bw timed out", stdin=subprocess.DEVNULL)
        except Exception as exc:  # health: allow BLE001 -- subprocess details can contain a session token
            raise RuntimeError("bw invocation failed") from exc

    def list_items(self) -> list[VaultItemMeta]:
        if not self.is_unlocked():
            return []
        raw = json.loads(self._run("list", "items") or "[]")
        out: list[VaultItemMeta] = []
        for item in raw if isinstance(raw, list) else []:
            if item.get("type") != 1 or not isinstance(item.get("login"), dict):
                continue
            login = item["login"]
            origins: list[str] = []
            for uri in login.get("uris") or []:
                if uri.get("match") == 5:  # Bitwarden URI match "Never": not a fill target
                    continue
                try:
                    origin = normalize_origin(str(uri.get("uri") or ""))
                except Exception:
                    continue
                # HTTPS-only is an intentional browser-vault policy: never make plaintext HTTP a
                # credential-fill target even when a Bitwarden/Vaultwarden item contains that URI.
                if origin.startswith("https://") and origin not in origins:
                    origins.append(origin)
            if not origins:
                continue
            username = str(login.get("username") or "").strip() or None
            out.append(VaultItemMeta(
                id=f"{self.prefix}{item.get('id')}", kind="login", label=str(item.get("name") or origins[0]),
                origin=origins[0], created_at=str(item.get("creationDate") or ""),
                identifier_type="username" if username else None, identifier=username,
                allowed_origins=tuple(origins)))
        return out

    def get_meta(self, handle: str) -> Optional[VaultItemMeta]:
        return next((m for m in self.list_items() if m.id == handle), None)

    def resolve_password(self, handle: str) -> str:
        return self._run("get", "password", handle[len(self.prefix):]).rstrip("\r\n")

    def resolve_otp(self, handle: str) -> Optional[str]:
        # `bw get totp <id>` mints the current code from the item's TOTP seed; "No TOTP available" otherwise.
        try:
            code = self._run("get", "totp", handle[len(self.prefix):]).strip()
        except Exception:
            return None
        return code if code.isdigit() else None


def _revoke_persisted_session() -> None:
    """Best-effort disk revocation; callers have already locked memory before this runs."""
    try:
        get_vault_store().revoke_external_session("bitwarden")
    except Exception:
        logger.warning("could not revoke persisted Bitwarden session", exc_info=True)


_unlock.register_persistent_session_revoker("bitwarden", _revoke_persisted_session)
