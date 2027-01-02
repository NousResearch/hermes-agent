"""1Password Login and Credit Card items as a vault backend (``op`` CLI).

Unlock: ``op signin --raw`` with the master password on stdin (desktop-app
integration or account-level auth) mints an ``OP_SESSION_<account>`` token.
A configured service-account token skips the prompt entirely (headless).
List: ``op item list --categories <category> --format json`` returns metadata and vault IDs.
Resolve: ``op item get <id> --vault <vault-id> ...`` names the authorized vault.
Card listing and resolution disable the CLI cache.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Optional

from agent.secret_sources.base import run_cli
from agent.secret_sources.onepassword import _OP_ENV_ALLOWLIST, _scrub, find_op
from agent.vault_backends.base import LoginBackend, UnlockRequired, run_with_stdin_secret
from agent.vault_backends import unlock as _unlock
from agent.vault_store import VaultItemMeta, normalize_origin

_TIMEOUT = 30.0
_CATEGORIES = {"login": "Login", "payment": "Credit Card"}


class OnePasswordLoginBackend(LoginBackend):
    name = "onepassword"
    display_name = "1Password"
    prefix = "op:"
    needs_unlock = True

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}
        from agent.secret_scope import get_secret
        env_name = str(self.cfg.get("service_account_token_env") or "OP_SERVICE_ACCOUNT_TOKEN")
        self._service_token = get_secret(env_name, "") or ""
        self._item_vaults: dict[str, tuple[str, str]] = {}  # item id -> (kind, vault id)

    # ── auth ────────────────────────────────────────────────────────────────

    def _op(self) -> Path:
        from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
        if (refused := run_elsewhere_refusal()) is not None:  # that backend writes the binary_path named here
            raise RuntimeError(refused)
        op = find_op(str(self.cfg.get("binary_path") or ""))
        if op is None:
            raise RuntimeError("1Password CLI (op) not found — install it or set vault.onepassword.binary_path")
        return op

    def _env(self, session_token: Optional[str]) -> dict[str, str]:
        from agent.secret_scope import get_secret
        env = {k: os.environ[k] for k in _OP_ENV_ALLOWLIST if k in os.environ and not k.startswith("OP_CONNECT_")}
        # op gives Connect precedence over a service account. Preserve the configured
        # service account’s vault scope even if the profile also has Connect credentials.
        if not self._service_token:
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
        return bool(self._service_token) or _unlock.is_unlocked(self.name)

    def unlock(self, master_password: str) -> None:
        """Mint a session token from the master password (consumed on stdin, never argv)."""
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
        token = None if self._service_token else _unlock.get_session_token(self.name)
        if not self._service_token and not token:
            raise UnlockRequired(self)
        proc = run_cli([str(self._op()), *args], env=self._env(token), timeout=_TIMEOUT, label="op",
                       timeout_message="op timed out", stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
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
        out: list[VaultItemMeta] = []
        selectors: dict[str, tuple[str, str]] = {}
        for kind, category in _CATEGORIES.items():
            args = ("item", "list", "--categories", category, "--format", "json")
            if kind == "payment":
                args += ("--cache=false",)
            raw = json.loads(self._run(*args) or "[]")
            for item in raw if isinstance(raw, list) else []:
                item_id = str(item.get("id") or "")
                if not item_id or item_id.startswith("-") or item_id in selectors:
                    continue
                vault = item.get("vault") or {}
                vault_id = str(vault.get("id") or "") if isinstance(vault, dict) else ""
                if self._service_token and not vault_id:
                    continue
                meta = _item_meta(self.prefix + item_id, kind, item)
                if meta is not None:
                    selectors[item_id] = (kind, vault_id)
                    out.append(meta)
        self._item_vaults = selectors
        return out

    def get_meta(self, handle: str) -> Optional[VaultItemMeta]:
        return next((m for m in self.list_items() if m.id == handle), None)

    def _item_selector(self, handle: str, kind: str = "login") -> list[str]:
        """Only read a listed item of the requested kind, naming the vault that listed it."""
        item_id = handle[len(self.prefix):]
        if item_id not in self._item_vaults:
            self.list_items()
        listed_kind, vault_id = self._item_vaults.get(item_id, ("", ""))
        if listed_kind != kind:
            raise RuntimeError(f"1Password {kind} item not found; list vault items again")
        return [item_id, "--vault", vault_id] if vault_id else [item_id]

    def resolve_password(self, handle: str) -> str:
        return self._run("item", "get", *self._item_selector(handle),
                         "--fields", "label=password", "--reveal").rstrip("\r\n")

    def resolve_otp(self, handle: str) -> Optional[str]:
        # `--otp` mints the current TOTP from the item's one-time-password field; items without one error out.
        try:
            code = self._run("item", "get", *self._item_selector(handle), "--otp").strip()
        except Exception:
            return None
        return code if code.isdigit() else None

    def resolve_secret(self, handle: str) -> dict[str, str]:
        selector = self._item_selector(handle, "payment")
        try:
            item = json.loads(self._run("item", "get", *selector, "--format", "json", "--reveal", "--cache=false"))
        except (RuntimeError, ValueError):
            raise RuntimeError("Could not read the 1Password Credit Card item.") from None
        if not isinstance(item, dict) or str(item.get("category") or "").replace("_", " ").lower() != "credit card":
            raise RuntimeError("The 1Password item is no longer a Credit Card.")
        return _card_fields(item.get("fields") or [])


def _item_meta(handle: str, kind: str, item: dict) -> Optional[VaultItemMeta]:
    created = str(item.get("created_at") or "")
    title = str(item.get("title") or "")
    if kind == "payment":
        # A card's contact website is not a merchant binding. Its list summary can contain card digits.
        return VaultItemMeta(id=handle, kind=kind, label=title or "Credit Card", origin=None, created_at=created)
    urls = [str(u["href"]) for u in item.get("urls") or [] if isinstance(u, dict) and u.get("href")]
    origins = _all_origins(urls)
    if not origins:
        return None
    username = str(item.get("additional_information") or "").strip() or None
    return VaultItemMeta(id=handle, kind=kind, label=title or origins[0], origin=origins[0], created_at=created,
                         identifier_type="username" if username else None, identifier=username,
                         allowed_origins=_web_origins(origins))


_CARD_FIELDS = {
    "cardholder_name": ("cardholder", "cardholder name"),
    "card_number": ("ccnum", "number", "card number"),
    "exp_month": ("expiry_month", "expiry month"),
    "exp_year": ("expiry_year", "expiry year"),
    "cvc": ("cvv", "cvc", "verification number"),
}


def _card_fields(fields: list[dict]) -> dict[str, str]:
    populated = [f for f in fields if isinstance(f, dict) and f.get("value")]
    values = {str(f["label"]).lower(): str(f["value"]).strip() for f in populated if f.get("label")}
    values.update({str(f["id"]).lower(): str(f["value"]).strip() for f in populated if f.get("id")})
    card = {key: next((values[a] for a in aliases if values.get(a)), "") for key, aliases in _CARD_FIELDS.items()}
    # 1Password's built-in MONTH_YEAR field is serialized as YYYYMM (some CLI versions use YYYY-MM).
    expiry = values.get("expiry") or values.get("expiry_date") or values.get("expiry date") or ""
    if match := re.fullmatch(r"([0-9]{4})-?(0[1-9]|1[0-2])", expiry):
        card["exp_month"] = card["exp_month"] or match[2]
        card["exp_year"] = card["exp_year"] or match[1]
    return {key: value for key, value in card.items() if value}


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
