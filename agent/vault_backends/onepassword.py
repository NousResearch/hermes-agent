"""1Password Login items as a vault backend (``op`` CLI).

Unlock: ``op signin --raw`` with the master password on stdin (desktop-app
integration or account-level auth) mints an ``OP_SESSION_<account>`` token.
A configured service-account token skips the prompt entirely (headless).
List: ``op item list --categories Login --format json`` → title, urls,
username, vault. Resolve: ``op item get <id> --vault <vault-id> ...`` (service
accounts reject an item read without a vault query).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from agent.secret_sources.base import run_cli
from agent.secret_sources.onepassword import _OP_ENV_ALLOWLIST, _scrub, find_op
from agent.vault_backends.base import LoginBackend, LoginBackendUnavailable, UnlockRequired, run_with_stdin_secret
from agent.vault_backends import unlock as _unlock
from agent.vault_store import VaultItemMeta, normalize_origin

logger = logging.getLogger(__name__)

_TIMEOUT = 30.0


class OnePasswordLoginBackend(LoginBackend):
    name = "onepassword"
    display_name = "1Password"
    prefix = "op:"
    needs_unlock = True

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}
        self._wrapper = str(self.cfg.get("authenticated_wrapper_path") or "").strip()
        self._service_token = ""
        if not self._wrapper:
            from agent.secret_scope import get_secret
            env_name = str(self.cfg.get("service_account_token_env") or "OP_SERVICE_ACCOUNT_TOKEN")
            self._service_token = get_secret(env_name, "") or ""
        self._item_vaults: dict[str, str] = {}  # item id -> vault id from the latest ``item list``

    # ── auth ────────────────────────────────────────────────────────────────

    def _op(self) -> Path:
        from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
        if (refused := run_elsewhere_refusal()) is not None:  # that backend writes the binary_path named here
            raise RuntimeError(refused)
        if self._wrapper:
            wrapper = Path(self._wrapper)
            if not wrapper.is_absolute() or not wrapper.is_file() or not os.access(wrapper, os.X_OK):
                raise LoginBackendUnavailable("1Password needs an absolute, executable authenticated wrapper.")
            return wrapper
        op = find_op(str(self.cfg.get("binary_path") or ""))
        if op is None:
            raise RuntimeError("1Password CLI (op) not found — install it or set vault.onepassword.binary_path")
        return op

    def _env(self, session_token: Optional[str]) -> dict[str, str]:
        from agent.secret_scope import get_secret
        env = {k: os.environ[k] for k in _OP_ENV_ALLOWLIST if k in os.environ and not k.startswith("OP_CONNECT_")}
        if self._wrapper:
            env.pop("OP_ACCOUNT", None)
            return {**env, "NO_COLOR": "1"}
        # Connect credentials outrank OP_SERVICE_ACCOUNT_TOKEN inside op, so they must come from the
        # profile's own secret scope like the service token does — never from the launch environment.
        for k in ("OP_CONNECT_HOST", "OP_CONNECT_TOKEN"):
            if v := get_secret(k, ""):
                env[k] = v
        env["NO_COLOR"] = "1"
        account = str(self.cfg.get("account") or "")
        if account:
            env["OP_ACCOUNT"] = account
        if self._service_token:
            env["OP_SERVICE_ACCOUNT_TOKEN"] = self._service_token
        elif session_token:
            # op signin --raw prints the bare token; the env var name carries the account shorthand,
            # which op also accepts as plain OP_SESSION for the default account.
            env[f"OP_SESSION_{account}" if account else "OP_SESSION"] = session_token
        return env

    def is_unlocked(self) -> bool:
        return bool(self._wrapper or self._service_token) or _unlock.is_unlocked(self.name)

    def unlock(self, master_password: str) -> None:
        """Mint a session token from the master password (consumed on stdin, never argv)."""
        if self._wrapper:
            raise LoginBackendUnavailable("The configured 1Password wrapper owns authentication.")
        generation = _unlock.begin_unlock(self.name)
        cmd = [str(self._op()), "signin", "--raw"]
        if account := str(self.cfg.get("account") or ""):
            cmd += ["--account", account]
        proc = run_with_stdin_secret(cmd, env=self._env(None), secret=master_password, timeout=_TIMEOUT, label="op")
        token = (proc.stdout or "").strip()
        if proc.returncode != 0 or not token:
            raise RuntimeError(f"1Password unlock failed: {_scrub(proc.stderr or '')[:200] or 'no session token'}")
        if not _unlock.store_session_token(self.name, token, generation):
            raise RuntimeError("1Password was locked while unlocking; try again")

    def _run(self, *args: str) -> str:
        headless = self._wrapper or self._service_token
        token = None if headless else _unlock.get_session_token(self.name)
        if not headless and not token:
            raise UnlockRequired(self)
        binary = self._op()
        try:
            proc = run_cli([str(binary), *args], env=self._env(token), timeout=_TIMEOUT, label="op",
                           timeout_message="op timed out", stdin=subprocess.DEVNULL)
        except RuntimeError:
            raise LoginBackendUnavailable("The 1Password CLI could not complete the request.") from None
        if proc.returncode != 0:
            if self._wrapper:
                raise LoginBackendUnavailable("The 1Password wrapper could not complete the request.")
            err = _scrub(proc.stderr or "")
            # A service account never holds a session, so an auth failure there is not a lock to undo:
            # surface op's own error instead of an unlock prompt that reports "already unlocked".
            if not self._service_token and any(w in err.lower() for w in ("session", "sign in", "not signed in")):
                _unlock.lock(self.name)
                raise UnlockRequired(self)
            raise RuntimeError(f"op failed: {err[:200]}")
        return proc.stdout or ""

    # ── backend contract ───────────────────────────────────────────────────
    def list_items(self) -> list[VaultItemMeta]:
        if not self.is_unlocked():
            return []
        try:
            raw = json.loads(self._run("item", "list", "--categories", "Login", "--format", "json"))
        except ValueError:
            raise LoginBackendUnavailable("1Password returned an invalid login listing.") from None
        if not isinstance(raw, list) or any(not isinstance(item, dict) for item in raw):
            raise LoginBackendUnavailable("1Password returned an invalid login listing.")
        out: list[VaultItemMeta] = []
        self._item_vaults = {}
        for item in raw:
            if not isinstance(item.get("urls") or [], list):
                raise LoginBackendUnavailable("1Password returned an invalid login listing.")
            vault = item.get("vault") or {}
            if not isinstance(item.get("id"), str) or not item["id"]:
                raise LoginBackendUnavailable("1Password returned an invalid login listing.")
            vault_id = vault.get("id") if isinstance(vault, dict) else None
            self._item_vaults[item["id"]] = vault_id if isinstance(vault_id, str) else ""
            urls = [str(u["href"]) for u in item.get("urls") or [] if isinstance(u, dict) and u.get("href")]
            origins = _all_origins(urls)
            if not origins:
                continue
            username = str(item.get("additional_information") or "").strip() or None
            out.append(VaultItemMeta(
                id=f"{self.prefix}{item.get('id')}", kind="login", label=str(item.get("title") or origins[0]),
                origin=origins[0], created_at=str(item.get("created_at") or ""),
                identifier_type="username" if username else None, identifier=username,
                allowed_origins=_web_origins(origins)))
        return out

    def get_meta(self, handle: str) -> Optional[VaultItemMeta]:
        try:
            return next((m for m in self.list_items() if m.id == handle), None)
        except (UnlockRequired, LoginBackendUnavailable):
            raise
        except (RuntimeError, TypeError, ValueError):
            raise LoginBackendUnavailable("1Password could not verify the selected login.") from None

    def _item_selector(self, handle: str) -> list[str]:
        """``op item get`` target for a listed login. A service account must name the item's vault
        (``--vault``) and ``item list`` reports it, so the vault comes from the same listing that
        proved the handle is a Login item; a handle nothing listed is refused before any secret read."""
        item_id = handle[len(self.prefix):]
        if item_id not in self._item_vaults:
            self.list_items()
        if item_id not in self._item_vaults:
            raise RuntimeError("1Password login not found; list logins again")
        vault_id = self._item_vaults[item_id]
        if (self._wrapper or self._service_token) and not vault_id:
            raise LoginBackendUnavailable("The selected 1Password login has no verified vault.")
        return [item_id, "--vault", vault_id] if vault_id else [item_id]

    def _has_otp(self, selector: list[str]) -> bool:
        """Inspect just the origin-checked login. Neither its fields nor provider diagnostics leave this backend."""
        try:
            item = json.loads(self._run("item", "get", *selector, "--format=json"))
        except ValueError:
            item = None
        invalid = "1Password returned invalid metadata for the selected login."
        if not isinstance(item, dict) or item.get("id") != selector[0] or item.get("category") != "LOGIN":
            raise LoginBackendUnavailable(invalid)
        if len(selector) > 1 and (not isinstance(item.get("vault"), dict) or item["vault"].get("id") != selector[2]):
            raise LoginBackendUnavailable(invalid)
        fields = item.get("fields")
        if not isinstance(fields, list):
            raise LoginBackendUnavailable(invalid)
        present = False
        for field in fields:
            if not isinstance(field, dict) or not isinstance(field.get("type"), str) or not field["type"]:
                raise LoginBackendUnavailable(invalid)
            if field["type"] == "OTP":
                if not isinstance(field.get("value"), str) or not field["value"].strip():
                    raise LoginBackendUnavailable(invalid)
                present = True
        return present

    def resolve_password(self, handle: str) -> str:
        selector = self._item_selector(handle)
        if self._wrapper:
            # Validate the selected item before any password write, after the browser's origin check.
            self._has_otp(selector)
        password = self._run("item", "get", *selector, "--fields", "label=password", "--reveal").rstrip("\r\n")
        if self._wrapper and not password:
            raise LoginBackendUnavailable("1Password returned an empty password for the selected login.")
        return password

    def resolve_otp(self, handle: str) -> Optional[str]:
        try:
            selector = self._item_selector(handle)
            if not self._has_otp(selector):
                return None
            code = self._run("item", "get", *selector, "--otp").strip()
        except (UnlockRequired, LoginBackendUnavailable):
            raise
        except RuntimeError:
            raise LoginBackendUnavailable("1Password could not read the selected authenticator.") from None
        if not code.isascii() or not code.isdigit() or not 6 <= len(code) <= 8:
            raise LoginBackendUnavailable("1Password returned an invalid authenticator code.")
        return code


def _web_origins(origins: list[str]) -> tuple:
    """Fill targets are browser pages, so app URIs (``androidapp://`` etc.) never
    widen the fill set; an item whose only URI is an app URI keeps its single
    (unfillable-from-a-page) origin exactly as before."""
    web = tuple(o for o in origins if o.startswith(("http://", "https://")))
    return web or (origins[0],)


def _all_origins(urls: list[str]) -> list[str]:
    """Every normalized origin saved on the item, deduped, order preserved.

    A 1Password Login item can carry several websites; each of them is a place the
    user told 1Password the credential belongs, so all of them are valid fill targets.
    """
    out: list[str] = []
    for u in urls:
        try:
            origin = normalize_origin(u)
        except Exception:
            continue
        if origin not in out:
            out.append(origin)
    return out
