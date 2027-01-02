"""Profile-local names and model routing over existing Hermes credential pools.

Only labels and opaque pool row IDs live in the preference section. Renaming a
borrowed or auto-seeded credential never edits its upstream credential record.
"""
from __future__ import annotations

from typing import Any


class AccountError(ValueError):
    """A requested account cannot safely be used. Never echo the supplied text."""


def _provider(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise AccountError("Choose a provider first.")
    return value.strip().lower()


def _prefs(provider: str, store: dict | None = None) -> dict:
    if store is None:
        from hermes_cli import auth
        store = auth._load_auth_store()
    providers = store.get("model_accounts", {})
    prefs = providers.get(provider, {}) if isinstance(providers, dict) else None
    if not isinstance(prefs, dict) or not isinstance(prefs.get("labels", {}), dict):
        raise AccountError("Invalid model account preferences.")
    return prefs


def _contains_secret(pool: Any, label: str) -> bool:
    return any(isinstance(value, str) and value and value in label
               for entry in pool.entries() for value in (entry.access_token, entry.refresh_token, entry.agent_key))


def _options(pool: Any, prefs: dict) -> list[dict]:
    options = []
    for row in pool.entries():
        label = prefs.get("labels", {}).get(row.id) or row.label or row.id
        if not isinstance(label, str) or not label.isprintable() or _contains_secret(pool, label):
            label = row.id
        options.append(dict(id=row.id, label=label, kind=row.auth_type, selected=row.id == prefs.get("default")))
    return options


def list_accounts(provider: str) -> list[dict]:
    """Safe picker payload, never a serialized credential or token hint."""
    from agent.credential_pool import load_pool
    provider = _provider(provider)
    return _options(load_pool(provider), _prefs(provider))


def _match(options: list[dict], account: str) -> str:
    if not isinstance(account, str) or not account.strip():
        raise AccountError("Specify an account name or ID.")
    name = account.strip().casefold()
    matches = [o for o in options if o["id"] == account.strip()]
    if not matches:
        matches = [o for o in options if o["label"].casefold() == name]
    if len(matches) != 1:
        raise AccountError("Unknown or ambiguous account. Choose a unique name or account ID.")
    return matches[0]["id"]


def _update(provider: str, account: str, label: str | None) -> None:
    from agent.credential_pool import load_pool
    from hermes_cli import auth
    provider = _provider(provider)
    clear = label is None and isinstance(account, str) and account.strip().casefold() == "auto"
    pool = None if clear else load_pool(provider)  # hydration can itself take the store lock
    with auth._auth_store_lock():
        store = auth._load_auth_store()
        prefs = _prefs(provider, store)
        if clear:
            prefs.pop("default", None)
        else:
            options = _options(pool, prefs)
            row_id = _match(options, account)
            if label is None:
                prefs["default"] = row_id
            else:
                if _contains_secret(pool, label):
                    raise AccountError("Do not use credentials in an account name.")
                name = label.strip().casefold()
                if any(name == o["id"].casefold() or (o["id"] != row_id and name == o["label"].casefold())
                       for o in options):
                    raise AccountError("That account name is already in use.")
                prefs.setdefault("labels", {})[row_id] = label.strip()
        store.setdefault("model_accounts", {})[provider] = prefs
        auth._save_auth_store(store)


def rename_account(provider: str, account: str, label: str) -> None:
    if (not isinstance(label, str) or not label.isprintable() or len(label.strip()) > 64
            or label.strip().casefold() in {"", "auto"}):
        raise AccountError("Use 1-64 printable characters for the account name; Auto is reserved.")
    _update(provider, account, label)


def set_default(provider: str, account: str) -> None:
    """Select by label or ID. Auto clears even a deleted or broken pin."""
    _update(provider, account, None)


def default_id(provider: str) -> str | None:
    pin = _prefs(_provider(provider)).get("default")
    if pin is not None and (not isinstance(pin, str) or not pin.strip()):
        raise AccountError("Invalid account selection. Choose Auto to clear it.")
    return pin


def account_view(pool: Any, row_id: str):
    """A private cursor and lease set, sharing the store's refresh/merge baselines."""
    from agent.credential_pool import CredentialPool
    rows = [e for e in pool.entries() if e.id == row_id] if pool is not None else []
    if len(rows) != 1:
        raise AccountError("Selected account is missing or incompatible. Choose a different account or Auto.")
    view = CredentialPool(pool.provider, rows)
    view._persisted_token_pairs = pool._persisted_token_pairs
    view._borrowed_root_ids = pool._borrowed_root_ids.copy()
    view._store_seen = pool._store_seen
    return view

def for_model(pool: Any):
    """Reattach the profile pin after endpoint filtering, never to admin operations."""
    provider = getattr(pool, "provider", None)
    if isinstance(provider, str) and provider and (pin := default_id(provider)):
        return account_view(pool, pin)
    return pool
