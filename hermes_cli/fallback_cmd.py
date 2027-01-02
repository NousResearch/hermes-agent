"""hermes fallback — manage the fallback provider chain (tried in order when the primary fails).

Subcommands: ``list`` (default), ``add`` (same picker as `hermes model`), ``remove``, ``clear``, ``check``
(readiness, in :mod:`hermes_cli.fallback_check`), ``sticky`` (Fallback Server Sticky Session state and
controls, in :mod:`agent.fsss`).
"""
from __future__ import annotations

import copy
import json
import time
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


def _print_fsss_summary_line() -> None:
    """One-line FSSS state under the chain listing; silent while the feature is untouched
    (opt-in default off — an untouched config prints nothing extra)."""
    try:
        from agent import fsss

        st = fsss.status()
    except Exception:  # health: allow BLE001 -- advisory display; never break `fallback list`
        return
    if not st.get("enabled") and not st.get("consecutive_failures") and not st.get("sticky_route"):
        return
    if st.get("active"):
        route = st.get("sticky_route") or {}
        desc = f"{route.get('model', '?')} (via {route.get('provider', '?')})" if route else "the fallback"
        until = time.strftime("%H:%M", time.localtime(st["sticky_until"])) if st.get("sticky_until") else "?"
        print(f"  🔒 Sticky session ARMED: {desc} is primary until ~{until} "
              f"({fsss.format_remaining(st.get('remaining_seconds') or 0)} left).")
    elif st.get("enabled"):
        print(f"  Sticky session: on — streak {st.get('consecutive_failures', 0)}/{st.get('trigger_failures')} "
              f"(arms a {float(st.get('duration_hours') or 0):g}h window); `hermes fallback sticky` for details.")
    print()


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
    _print_fsss_summary_line()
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


def _fsss_set_key(leaf: str, value: str) -> None:
    """Write one ``fallback.sticky_session.*`` key through the canonical ``hermes config set``
    path (schema validation + coercion + live-gateway note all come with it)."""
    from hermes_cli.gateway_platform_live import set_config_value_live

    set_config_value_live(f"fallback.sticky_session.{leaf}", value)


def _print_fsss_status(fsss, *, json_mode: bool = False) -> None:
    st = fsss.status()
    if json_mode:
        print(json.dumps(st, indent=2, sort_keys=True))
        return
    print("\n  Fallback Server Sticky Session (FSSS)")
    print(f"    Enabled:   {'yes' if st['enabled'] else 'no (opt-in)'}")
    print(f"    Trigger:   {st['trigger_failures']} consecutive primary availability failures")
    print(f"    Duration:  {float(st['duration_hours']):g}h once armed")
    if st["active"]:
        route = st.get("sticky_route") or {}
        desc = f"{route.get('model', '?')} (via {route.get('provider', '?')})" if route else "the fallback"
        until = time.strftime("%H:%M", time.localtime(st["sticky_until"])) if st.get("sticky_until") else "?"
        print(f"    State:     ARMED — {desc} is the sticky primary until ~{until} "
              f"({fsss.format_remaining(st['remaining_seconds'])} left)")
        print(f"    Streak:    {st['consecutive_failures']}/{st['trigger_failures']}")
    elif not st["enabled"]:
        print("    State:     off — enable with:  hermes fallback sticky on")
    else:
        print(f"    State:     idle — streak {st['consecutive_failures']}/{st['trigger_failures']} "
              f"(window arms at {st['trigger_failures']})")
    print("    Config:    fallback.sticky_session.{enabled,trigger_failures,duration_hours}")
    print(f"    File:      {st['state_file']}\n")


def cmd_fallback_sticky(args) -> None:
    """``hermes fallback sticky [status|on|off|set|deactivate]`` — FSSS state and controls."""
    from agent import fsss

    action = getattr(args, "sticky_action", None) or "status"
    if action == "status":
        _print_fsss_status(fsss, json_mode=bool(getattr(args, "json", False)))
        return
    if action == "deactivate":
        st = fsss.status()
        fsss.deactivate(reason="cli")
        print()
        if st.get("active") or st.get("consecutive_failures"):
            print("  ✓ FSSS cleared — window closed, failure streak reset to 0.")
        else:
            print("  Nothing to deactivate — no open window and no failure streak.")
        print()
        return
    if action == "on":
        _fsss_set_key("enabled", "true")
        print("\n  ✓ FSSS enabled (fallback.sticky_session.enabled=true).")
    elif action == "off":
        _fsss_set_key("enabled", "false")
        print("\n  ✓ FSSS disabled (fallback.sticky_session.enabled=false); any stored window is")
        print("    cleared on the next routing check — prompts go primary-first again.")
    elif action == "set":
        hours = float(getattr(args, "hours", 0) or 0)
        if hours < 0.1:
            print("\n  Duration must be >= 0.1 hours — e.g. `hermes fallback sticky set 6`.")
            raise SystemExit(2)
        _fsss_set_key("duration_hours", str(hours))
        print(f"\n  ✓ fallback.sticky_session.duration_hours = {hours:g}")
        trigger = getattr(args, "trigger", None)
        if trigger is not None:
            if int(trigger) < 1:
                print("  --trigger must be >= 1.")
                raise SystemExit(2)
            _fsss_set_key("trigger_failures", str(int(trigger)))
            print(f"  ✓ fallback.sticky_session.trigger_failures = {int(trigger)}")
    else:
        print(f"\n  Unknown sticky action: {action}")
        print("  Use one of: status, on, off, set, deactivate\n")
        raise SystemExit(2)
    _print_fsss_status(fsss)


def cmd_fallback(args) -> None:
    """Top-level dispatcher for ``hermes fallback [subcommand]``."""
    sub = getattr(args, "fallback_command", None)
    handler = _SUBCOMMANDS.get(sub)
    if handler is None:
        print(f"Unknown fallback subcommand: {sub}")
        print("Use one of: list, add, remove, clear, check, sticky")
        raise SystemExit(2)
    handler(args)


_SUBCOMMANDS = {
    **dict.fromkeys((None, "", "list", "ls"), cmd_fallback_list), "add": cmd_fallback_add,
    **dict.fromkeys(("remove", "rm"), cmd_fallback_remove), "clear": cmd_fallback_clear,
    "check": cmd_fallback_check, "sticky": cmd_fallback_sticky,
}
