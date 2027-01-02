"""hermes fallback — manage the fallback provider chain (tried in order when the primary fails).

Subcommands: ``list`` (default), ``add`` (same picker as `hermes model`), ``move FROM TO``,
``remove``, ``clear``, ``check``
(readiness, in :mod:`hermes_cli.fallback_check`).
"""
from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional

from hermes_cli.fallback_check import cmd_fallback_check, print_dropped_entries
from hermes_cli.fallback_config import describe_dropped_fallback_entries, get_fallback_chain

# Normalized fallback chain (merges legacy ``fallback_model``); always a fresh copy.
_read_chain = get_fallback_chain


_MISSING_ACTIVE_PROVIDER = object()
_ENV_REF_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def _identity(entry: dict[str, Any]):
    """BackendIdentity for a ``{provider, model, base_url?}`` entry."""
    from agent.backend_identity import BackendIdentity, entry_credential
    return BackendIdentity.build(provider=entry.get("provider"), model=entry.get("model"),
                                 base_url=entry.get("base_url"), credential=entry_credential(entry))


def _write_chain(config: dict[str, Any], chain: list[dict[str, Any]]) -> None:
    """Persist the chain to ``fallback_providers``; drop the legacy key so there is one source of truth."""
    config["fallback_providers"] = chain
    config.pop("fallback_model", None)


def _format_entry(entry: dict[str, Any]) -> str:
    """One-line human-readable rendering of a fallback entry."""
    base = entry.get("base_url")
    return f"{entry.get('model', '?')}  (via {entry.get('provider', '?')}){f'  [{base}]' if base else ''}"


def _extract_fallback_from_model_cfg(model_cfg: Any) -> Optional[dict[str, Any]]:
    """Pull the ``{provider, model, base_url?, api_mode?, key_env?|api_key?}`` dict from a ``config["model"]`` snapshot."""
    if not isinstance(model_cfg, dict):
        return None
    provider = (model_cfg.get("provider") or "").strip()
    model = (model_cfg.get("default") or model_cfg.get("model") or "").strip()  # the picker writes ``model.default``
    if not provider or not model:
        return None
    entry: dict[str, Any] = {"provider": provider, "model": model}
    entry.update({key: value for key in ("base_url", "api_mode") if (value := (model_cfg.get(key) or "").strip())})
    # ``resolve_entry_api_key`` returns ``api_key`` verbatim, so a ``${NAME}`` reference (what the
    # custom-endpoint flow writes) must become ``key_env`` or the literal text is sent as the token.
    api_key = str(model_cfg.get("api_key") or "").strip()
    env_ref = _ENV_REF_RE.match(api_key)
    if key_env := str(model_cfg.get("key_env") or model_cfg.get("api_key_env") or "").strip():
        entry["key_env"] = key_env
    elif env_ref:
        entry["key_env"] = env_ref.group(1)
    elif api_key:
        entry["api_key"] = api_key
    return entry


def _snapshot_auth_active_provider() -> Any:
    """Return the current ``active_provider`` in auth.json."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store

    with _auth_store_lock():
        store = _load_auth_store()
        return store.get("active_provider", _MISSING_ACTIVE_PROVIDER)


def _restore_auth_active_provider(value: Any) -> None:
    """Write back a previously snapshotted ``active_provider`` value."""
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store

    with _auth_store_lock():
        store = _load_auth_store()
        if value is _MISSING_ACTIVE_PROVIDER:
            store.pop("active_provider", None)
        else:
            store["active_provider"] = value
        _save_auth_store(store)


def _restore_model_cfg(model_before: Any) -> None:
    """Restore ``config["model"]`` to a previously-captured snapshot."""
    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    cfg.pop("model", None)
    if model_before is not None:
        cfg["model"] = copy.deepcopy(model_before)
    save_config(cfg)


def _restore_primary_route(model_before: Any, active_provider_before: Any) -> None:
    """Attempt both halves of temporary picker-route restoration."""
    errors: list[BaseException] = []
    try:
        _restore_model_cfg(model_before)
    except BaseException as exc:
        errors.append(exc)
    try:
        _restore_auth_active_provider(active_provider_before)
    except BaseException as exc:
        errors.append(exc)
    if errors:
        details = "; ".join(str(exc) for exc in errors)
        raise RuntimeError(f"Could not fully restore the primary route: {details}") from errors[0]


def _entries(n: int) -> str:
    return f"{n} {'entry' if n == 1 else 'entries'}"


def _print_chain(heading: str, chain: list[dict[str, Any]]) -> None:
    print(f"  {heading} ({_entries(len(chain))}):")
    print("".join(f"    {i}. {_format_entry(entry)}\n" for i, entry in enumerate(chain, 1)))


def _load_chain(empty_message: str):
    """Load config + chain; print ``empty_message`` block and return ``(config, None)`` when empty.

    Declared-but-unusable entries get the dropped-entry diagnostic instead of
    ``empty_message``: 'nothing declared' and 'declared but 0 usable' are different states."""
    from hermes_cli.config import load_config
    config = load_config()
    chain = _read_chain(config)
    if not chain:
        if dropped := describe_dropped_fallback_entries(config):
            print_dropped_entries(dropped, 0)
        else:
            print(f"\n{empty_message}\n")
    return config, chain or None


def _describe_primary(config: dict[str, Any]) -> Optional[str]:
    """One-line description of the primary model for display purposes."""
    model_cfg = config.get("model")
    if isinstance(model_cfg, dict):
        provider = (model_cfg.get("provider") or "?").strip() or "?"
        model = (model_cfg.get("default") or model_cfg.get("model") or "?").strip() or "?"
        return f"{model}  (via {provider})"
    return model_cfg.strip() or None if isinstance(model_cfg, str) else None


def cmd_fallback_list(args) -> None:
    """Print the current fallback chain."""
    config, chain = _load_chain("  No fallback providers configured.")
    if chain is None:
        print("  Add one with:  hermes fallback add\n")
        return
    print()
    if primary := _describe_primary(config):
        print(f"  Primary:   {primary}\n")
    _print_chain("Fallback chain", chain)
    if dropped := describe_dropped_fallback_entries(config):
        print_dropped_entries(dropped, len(chain))
    print("  Tried in order when the primary fails (rate-limit, 5xx, connection errors).")
    print("  Docs: https://hermes-agent.nousresearch.com/docs/user-guide/features/fallback-providers\n")


def cmd_fallback_add(args) -> None:
    """Launch the same picker as `hermes model`, then append the selection to the chain."""
    from hermes_cli.main import _require_tty, select_provider_and_model
    from hermes_cli.config import load_config, read_raw_config, save_config
    _require_tty("fallback add")

    # Snapshot BEFORE the picker runs; both route stores must be restored on every exit path.
    model_before = copy.deepcopy(load_config().get("model"))
    active_provider_before = _snapshot_auth_active_provider()
    print("\n  Adding a fallback provider.  The picker below is the same one used by\n"
          "  `hermes model` — select the provider + model you want as a fallback.\n")

    try:
        select_provider_and_model(args=args)
        # Only the key is read raw: ``load_config()`` expands ``api_key: ${NAME}`` to the secret, which would
        # then be written into ``fallback_providers`` in plain text. The route needs the loaded config, since
        # a managed ``model.provider`` is not in the user's file.
        raw_model = read_raw_config().get("model")
        picked = load_config().get("model")
        if isinstance(picked, dict):
            keys = raw_model if isinstance(raw_model, dict) else {}
            picked = {**picked, **{name: keys.get(name) for name in ("api_key", "key_env", "api_key_env")}}
        new_entry = _extract_fallback_from_model_cfg(picked)
    except BaseException as picker_error:
        try:
            _restore_primary_route(model_before, active_provider_before)
        except Exception as restore_error:
            picker_error.add_note(
                "Could not fully restore the primary route after fallback "
                f"selection failed: {restore_error}"
            )
        raise

    # From here onward no identity/import/append failure can strand the temporary picker route.
    _restore_primary_route(model_before, active_provider_before)

    if not new_entry:
        print("\n  No fallback added.")
        return

    from agent.backend_identity import same_deployment
    new_ident = _identity(new_entry)
    primary_entry = _extract_fallback_from_model_cfg(model_before)
    if primary_entry and same_deployment(_identity(primary_entry), new_ident):
        print(f"\n  Selected model matches the current primary ({_format_entry(new_entry)}).")
        print("  A provider cannot be a fallback for itself — no change.")
        return

    # Reload after primary restoration; picker-created providers/credentials remain.
    final_cfg = load_config()
    chain = _read_chain(final_cfg)
    if any(same_deployment(_identity(existing), new_ident) for existing in chain):
        print(f"\n  {_format_entry(new_entry)} is already in the fallback chain — skipped.")
        return
    chain.append(new_entry)
    _write_chain(final_cfg, chain)
    save_config(final_cfg)
    print(f"\n  Added fallback: {_format_entry(new_entry)}")
    print(f"  Chain is now {_entries(len(chain))} long.\n")
    print("  Run `hermes fallback list` to view, or `hermes fallback remove` to delete.")


def cmd_fallback_remove(args) -> None:
    """Pick an entry from the chain and remove it."""
    from hermes_cli.config import save_config
    config, chain = _load_chain("  No fallback providers configured — nothing to remove.")
    if chain is None:
        return

    # The curses menu owns its own non-TTY guard and numbered fallback; -1 means cancelled.
    from hermes_cli.setup import _curses_prompt_choice
    idx = _curses_prompt_choice("Select a fallback to remove:", [_format_entry(e) for e in chain] + ["Cancel"], 0)
    if idx is None or idx < 0 or idx >= len(chain):
        print("\n  Cancelled — no change.")
        return
    removed = chain.pop(idx)
    _write_chain(config, chain)
    save_config(config)
    print(f"\n  Removed fallback: {_format_entry(removed)}")
    print(f"  Chain is now {_entries(len(chain))} long.\n" if chain else "  Fallback chain is now empty.\n")


def cmd_fallback_move(args) -> None:
    """Reorder by displayed position, writing only the user's unexpanded declarations."""
    from hermes_cli.config import is_managed, managed_error
    from hermes_cli.config_backend import ConfigWriteError, supports_file_tooling
    from hermes_cli.config_env_refs import expand_config_refs
    from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError

    config, chain = _load_chain("  No fallback providers configured — nothing to move.")
    if chain is None:
        return
    if dropped := describe_dropped_fallback_entries(config):
        print_dropped_entries(dropped, len(chain))
    source, target = args.from_position, args.to_position
    for label, position in (("FROM", source), ("TO", target)):
        if not 1 <= position <= len(chain):
            print(f"{label} must be between 1 and {len(chain)}.")
            raise SystemExit(2)
    if source == target:
        print(f"  Fallback already at position {source}.")
        return
    if is_managed():
        managed_error("reorder fallback providers")
        raise SystemExit(1)

    store = ConfigStore.active()
    guard = {"expected_version": store.cas_version()} if supports_file_tooling() else {}
    raw = store.read(ConfigLayer.RAW, on_error=OnReadError.RAISE)
    rows = []
    for key in ("fallback_providers", "fallback_model"):
        value = raw.get(key, [])
        rows.extend(value if isinstance(value, list) else [value])

    # Keep unusable declarations in their slots. A hidden duplicate could become the
    # winning route after a move, so require a one-to-one match with `fallback list`.
    expanded = expand_config_refs(rows)
    slots = [
        i for i, row in enumerate(expanded)
        if isinstance(row, dict) and row and not describe_dropped_fallback_entries({"fallback_providers": row})
    ]
    visible = [expanded[i] for i in slots]
    if len(slots) != len(chain) or _read_chain({"fallback_providers": visible}) != chain:
        raise SystemExit("Cannot safely reorder this chain. Check for duplicate or managed entries in config.yaml.")

    entries = [rows[i] for i in slots]
    entries.insert(target - 1, entries.pop(source - 1))
    for i, entry in zip(slots, entries):
        rows[i] = entry
    try:
        store.patch_keys(
            set_keys={"fallback_providers": rows},
            unset_keys=("fallback_model",) if "fallback_model" in raw else (),
            **guard,
        )
    except ConfigWriteError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"\n  Moved fallback from position {source} to {target}.\n")
    _print_chain("Fallback chain", entries)


def cmd_fallback_clear(args) -> None:
    """Remove all fallback entries (with confirmation)."""
    from hermes_cli.config import save_config
    config, chain = _load_chain("  No fallback providers configured — nothing to clear.")
    if chain is None:
        return
    print()
    _print_chain("Current fallback chain", chain)
    try:
        resp = input("  Clear all entries? [y/N]: ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print("\n  Cancelled.")
        return
    if resp not in {"y", "yes"}:
        print("  Cancelled — no change.")
        return
    _write_chain(config, [])
    save_config(config)
    print("\n  Fallback chain cleared.\n")


def cmd_fallback(args) -> None:
    """Top-level dispatcher for ``hermes fallback [subcommand]``."""
    sub = getattr(args, "fallback_command", None)
    handler = _SUBCOMMANDS.get(sub)
    if handler is None:
        print(f"Unknown fallback subcommand: {sub}")
        print("Use one of: list, add, move, remove, clear, check")
        raise SystemExit(2)
    handler(args)


_SUBCOMMANDS = {
    **dict.fromkeys((None, "", "list", "ls"), cmd_fallback_list), "add": cmd_fallback_add,
    **dict.fromkeys(("remove", "rm"), cmd_fallback_remove), "clear": cmd_fallback_clear,
    "move": cmd_fallback_move,
    "check": cmd_fallback_check,
}
