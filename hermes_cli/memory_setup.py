"""hermes memory setup|status — configure memory provider plugins."""

from __future__ import annotations

import logging
import os
import sys
import shlex
from pathlib import Path

from hermes_constants import get_hermes_home
from hermes_cli.secret_prompt import masked_secret_prompt
from utils.text import sanitize_display_text

logger = logging.getLogger(__name__)

_CANCELLED = -1


def _curses_select(
    title: str, items: list[tuple[str, str]], default: int = 0, *, cancel_returns: int | None = None
) -> int:
    """Interactive single-select with arrow keys."""
    from hermes_cli.curses_ui import curses_radiolist

    if cancel_returns is None:
        cancel_returns = default
    display_items = [f"{label} - {desc}" if desc else label for label, desc in items]
    result = curses_radiolist(title, display_items, selected=default, cancel_returns=cancel_returns)
    _clear_interactive_transition()
    return result


def _print_cancelled_setup() -> None:
    print("\n  Cancelled. No changes saved.\n")


def _clear_interactive_transition() -> None:
    """Clear stale curses content before entering a follow-up setup screen."""
    if not sys.stdout.isatty():
        return
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()


def _prompt(label: str, default: str | None = None, secret: bool = False) -> str:
    """Prompt for a value with optional default and secret masking."""
    suffix = f" [{default}]" if default else ""
    if secret:
        val = masked_secret_prompt(f"  {label}{suffix}: ")
    else:
        sys.stdout.write(f"  {label}{suffix}: ")
        sys.stdout.flush()
        val = sys.stdin.readline().strip()
    return val or (default or "")


def memory_provider_dependency_inputs(provider_name: str) -> tuple[dict, dict]:
    """Read one candidate declaration for preparation and passive readiness."""
    from hermes_cli.plugins_cmd import PluginOperationError, _read_manifest_for_install
    from pm.package import InstallError
    from pm.plugin_inputs import Candidates
    from pm.workspace import _is_member_candidate
    from plugins.memory import find_provider_dir

    plugin_dir = find_provider_dir(provider_name)
    if not plugin_dir:
        return {}, {}
    try:
        meta = _read_manifest_for_install(plugin_dir)
        member = _is_member_candidate(plugin_dir)
    except (PluginOperationError, OSError, ValueError) as exc:
        raise InstallError(provider_name, str(exc)) from exc

    extra = meta.get("extra")
    extras = [extra] if isinstance(extra, str) and extra else []
    if not extras and not member:
        return meta, {}

    # Without a proposed home, selection retains every configured member.
    inputs = {"plugins": Candidates([plugin_dir])} if member else {}
    return meta, {"extras": extras, **inputs}


def prepare_memory_provider_dependencies(provider_name: str) -> tuple[dict, str | None]:
    """Prepare the candidate union; PM owns constraint and currency checks."""
    import pm

    meta, inputs = memory_provider_dependency_inputs(provider_name)
    if not inputs:
        return meta, None
    pm.sync_venv(explicit=True, **inputs)
    from hermes_cli.plugins_loader import adopt_published_dependencies
    from pm.environments import running_from_selected_environment
    from pm.paths import repo_root

    # The sync may publish a new generation; move onto it now when nothing already imported changes,
    # so the provider's SDK imports in this process (setup wizard, Desktop backend) without a restart.
    adopt_published_dependencies()

    return meta, "installed" if running_from_selected_environment(repo_root()) else "restart_required"


def _install_dependencies(provider_name: str) -> str | None:
    """Render CLI preparation and external-sidecar guidance; return PM preparation status."""
    import subprocess

    meta, status = prepare_memory_provider_dependencies(provider_name)
    if status:
        print(f"  ✓ Dependencies prepared for {provider_name}")
        if status == "restart_required":
            print("  Restart Hermes to use the prepared dependencies.")

    # Also show external (non-pip) dependencies that are missing.
    for dep in meta.get("external_dependencies", []):
        check_cmd = dep.get("check", "")
        install_cmd = dep.get("install", "")
        if check_cmd:
            try:
                subprocess.run(shlex.split(check_cmd), check=True, capture_output=True, timeout=5)
            except Exception:
                if install_cmd:
                    print(f"\n  ⚠ '{dep.get('name', '')}' not found. Install with:")
                    print(f"    {install_cmd}")
    return status


def _schema_of(provider) -> list:
    return provider.get_config_schema() if hasattr(provider, "get_config_schema") else []


def _one_line(description: object) -> str:
    """A manifest description as printable text on a single line."""
    return " ".join(sanitize_display_text(str(description or "")).split())


def _get_available_providers() -> list:
    """Every provider the user can choose as ``(name, setup_hint, provider)`` tuples. One that is not
    turned on yet is not loaded: its hint is its manifest description and its ``provider`` is None
    (:func:`_load_chosen` loads it once chosen). One in ``plugins.disabled`` is left out."""
    not_loaded: frozenset = frozenset()
    try:
        from plugins.memory import (
            discover_memory_providers, load_memory_provider, memory_provider_turned_off, memory_providers_not_turned_on)
        not_loaded = memory_providers_not_turned_on()
        raw = discover_memory_providers()
    except Exception as exc:
        logger.warning("Memory provider discovery via plugins.memory failed: %s", exc, exc_info=True)
        raw = []

    results = []
    for name, desc, available in raw:
        if name in not_loaded:
            if not memory_provider_turned_off(name):
                results.append((name, _one_line(desc) or "installed plugin", None))
            continue
        try:
            provider = load_memory_provider(name)
            if not provider:
                continue
        except Exception as exc:
            logger.warning("Memory provider '%s' failed to load: %s", name, exc, exc_info=True)
            continue
        schema = _schema_of(provider)
        has_secrets = any(f.get("secret") for f in schema)
        has_non_secrets = any(not f.get("secret") for f in schema)
        if has_secrets and has_non_secrets:
            setup_hint = "API key / local"
        elif has_secrets:
            setup_hint = "requires API key"
        elif not schema:
            setup_hint = "no setup needed"
        else:
            setup_hint = "local"
        results.append((name, setup_hint, provider))
    return results


def _turned_off_providers() -> list[tuple[str, str]]:
    """``(name, notice)`` of each installed provider ``plugins.disabled`` lists; the notice names the way back on."""
    from plugins.memory import list_memory_provider_names, parked_provider_notice
    return [(name, notice) for name in list_memory_provider_names() if (notice := parked_provider_notice(name))]


def _find_provider(providers: list, provider_name: str):
    return next((p for p in providers if p[0] == provider_name), None)


def _load_chosen(name: str, provider):
    """The provider the user chose, loaded now if the list did not. None after saying why it cannot be
    used, in which case the caller stops with the config unchanged."""
    if provider is not None:
        return provider
    from plugins.memory import load_memory_provider
    provider = load_memory_provider(name)
    if provider is None:
        print(f"\n  Memory provider '{name}' is installed but could not be loaded; `hermes logs` shows the error.")
        print("  No changes saved.\n")
    return provider


def _catalog_install_hint(provider_name: str):
    """The install command for a catalog memory provider that resolves nowhere, else None."""
    from plugins.memory import find_provider_dir
    from hermes_cli.memory_provider_migration import catalog_install_hint
    if not provider_name or find_provider_dir(provider_name) is not None:
        return None
    return catalog_install_hint(provider_name, category="memory")


def _post_setup_hook(provider, config: dict) -> bool:
    """Normalize the ``memory`` block; True when the provider's ``post_setup`` took over (it owns
    config, connection test and activation), so the caller must stop."""
    if not isinstance(config.get("memory"), dict):
        config["memory"] = {}
    if hasattr(provider, "post_setup"):
        provider.post_setup(str(get_hermes_home()), config)
        return True
    return False


def _finish_post_setup(name: str, provider, config: dict, dep_status: str | None) -> bool:
    """Run ``post_setup`` when the provider defines one. True when the caller must stop: the wizard
    ran, or its dependencies landed in a generation this process could not adopt, where the wizard
    would only find its SDK missing (the next process boots into that generation)."""
    if dep_status == "restart_required" and hasattr(provider, "post_setup"):
        print(f"  Re-run `hermes memory setup {name}` to finish configuring {name}.\n")
        return True
    return _post_setup_hook(provider, config)


def cmd_setup_provider(provider_name: str) -> None:
    """Run memory setup for a specific provider, skipping the picker."""
    from hermes_cli.config import load_config, save_config
    from plugins.memory import parked_provider_notice

    if notice := parked_provider_notice(provider_name):
        print(f"\n  {notice}\n")
        return
    match = _find_provider(_get_available_providers(), provider_name)
    if not match:
        from plugins.memory import list_memory_provider_names
        if provider_name in list_memory_provider_names():  # turned on, but the list could not load it
            _load_chosen(provider_name, None)
            return
        print(f"\n  Memory provider '{provider_name}' not found.")
        install = _catalog_install_hint(provider_name)
        if install:
            print(f"  It is a catalog plugin that is not installed. Install it with: {install}\n")
        else:
            print("  Run 'hermes memory setup' to see available providers.\n")
        return
    name, _, provider = match
    provider = _load_chosen(name, provider)
    if provider is None:
        return

    _clear_interactive_transition()
    dep_status = _install_dependencies(name)
    config = load_config()
    if _finish_post_setup(name, provider, config, dep_status):
        return
    # Fallback: generic schema-based setup (same as cmd_setup)
    config["memory"]["provider"] = name
    save_config(config)
    print(f"\n  Memory provider: {name}")
    print("  Activation saved to config.yaml\n")


def _prompt_schema_fields(name: str, schema: list, provider_config: dict, env_writes: dict) -> bool:
    """Walk a provider's config schema, prompting per field. False when the user cancelled."""
    print(f"\n  Configuring {name}:\n")
    for field in schema:
        key = field["key"]
        desc = field.get("description", key)
        default = field.get("default")
        # Dynamic default: look up default from another field's value
        default_from = field.get("default_from")
        if default_from and isinstance(default_from, dict):
            ref_value = provider_config.get(default_from.get("field", ""), "")
            ref_map = default_from.get("map", {})
            if ref_value and ref_value in ref_map:
                default = ref_map[ref_value]
        is_secret = field.get("secret", False)
        choices = field.get("choices")
        env_var = field.get("env_var")
        url = field.get("url")

        when = field.get("when")
        if when and isinstance(when, dict) and not all(provider_config.get(k) == v for k, v in when.items()):
            continue

        if choices and not is_secret:
            current = provider_config.get(key, default)
            current_idx = choices.index(current) if current and current in choices else 0
            sel = _curses_select(
                f"  {desc}", [(c, "") for c in choices], default=current_idx, cancel_returns=_CANCELLED
            )
            if sel == _CANCELLED:
                _print_cancelled_setup()
                return False
            provider_config[key] = choices[sel]
        elif is_secret:
            existing = os.environ.get(env_var, "") if env_var else ""
            if existing:
                masked = f"...{existing[-4:]}" if len(existing) > 4 else "set"
                val = _prompt(f"{desc} (current: {masked}, blank to keep)", secret=True)
            else:
                if url:
                    print(f"  Get yours at {url}")
                val = _prompt(desc, secret=True)
            if val and env_var:
                env_writes[env_var] = val
        else:
            effective_default = provider_config.get(key) or default
            val = _prompt(desc, default=str(effective_default) if effective_default else None)
            if val:
                provider_config[key] = val
                if env_var and env_var not in env_writes:
                    env_writes[env_var] = val
    return True


def _save_active_provider(name: str) -> None:
    """Persist ``memory.provider`` onto a fresh read of config.yaml.

    The wizard blocks on the picker and the schema prompts; saving the snapshot read before
    them would revert anything another writer saved meanwhile.
    """
    from hermes_cli.config import load_config, save_config

    config = load_config()
    if not isinstance(config.get("memory"), dict):
        config["memory"] = {}
    config["memory"]["provider"] = name
    save_config(config)


def cmd_setup(args) -> None:
    """Interactive memory provider setup wizard."""
    from hermes_cli.config import load_config

    providers = _get_available_providers()
    turned_off = [] if providers else _turned_off_providers()
    if turned_off:
        print("\n  No installed memory provider is turned on.")
        for _, notice in turned_off:
            print(f"  {notice}")
        print()
        return
    if not providers:
        print("\n  No memory provider plugins detected.")
        print("  Install one from the plugin catalog (e.g. `hermes plugins install honcho`; "
              "`hermes plugins browse` lists them) and try again.\n")
        return

    items = [(name, f"— {desc}") for name, desc, _ in providers]
    items.append(("Built-in only", "— MEMORY.md / USER.md (default)"))
    # Start on the active provider so Enter keeps it; "Built-in only" when none is set.
    memory_cfg = load_config().get("memory")
    current_provider = (memory_cfg.get("provider") if isinstance(memory_cfg, dict) else "") or ""
    default_idx = next((i for i, (pname, _, _) in enumerate(providers) if pname == current_provider),
                       len(items) - 1)
    selected = _curses_select("Memory provider setup", items, default=default_idx, cancel_returns=_CANCELLED)
    if selected == _CANCELLED:
        _print_cancelled_setup()
        return

    if selected >= len(providers):
        _save_active_provider("")
        print("\n  ✓ Memory provider: built-in only")
        print("  Saved to config.yaml\n")
        return

    name, _, provider = providers[selected]
    provider = _load_chosen(name, provider)
    if provider is None:
        return
    _clear_interactive_transition()
    dep_status = _install_dependencies(name)
    config = load_config()
    if _finish_post_setup(name, provider, config, dep_status):
        return

    provider_config = config["memory"].get(name, {})
    if not isinstance(provider_config, dict):
        provider_config = {}
    env_writes: dict = {}
    schema = _schema_of(provider)
    if schema and not _prompt_schema_fields(name, schema, provider_config, env_writes):
        return

    _save_active_provider(name)

    if provider_config and hasattr(provider, "save_config"):
        try:
            provider.save_config(provider_config, str(get_hermes_home()))
        except Exception as e:
            print(f"  Failed to write provider config: {e}")
    if env_writes:
        _write_env_vars(env_writes)

    print(f"\n  Memory provider: {name}")
    print("  Activation saved to config.yaml")
    if provider_config:
        print("  Provider config saved")
    if env_writes:
        print("  API keys saved to .env")
    print("\n  Start a new session to activate.\n")


def _write_env_vars(
    env_writes: dict, hermes_home: str | os.PathLike[str] | None = None) -> None:
    """Persist memory-provider env vars through the canonical ``.env`` writer.

    Delegates to ``hermes_cli.config.save_env_value`` so every key flows
    through the same input-validation gate as every other ``.env`` writer:
    the ``_ENV_VAR_NAME_RE`` regex (no malformed identifiers), the
    ``_ENV_VAR_NAME_DENYLIST`` (no ``LD_PRELOAD`` / ``PYTHONPATH`` /
    ``HERMES_HOME`` / etc.), CR/LF stripping on the value, and the atomic
    0o600-from-creation write (no TOCTOU permission window).

    Validation failures (``ValueError`` from ``save_env_value`` — a
    denylisted name or an identifier rejected by ``_ENV_VAR_NAME_RE``) are
    surfaced and skipped rather than aborting the wizard, so a single bad
    key from one schema field doesn't take down the rest of the batch.
    Non-validation errors (filesystem failures, permission errors) are
    intentionally NOT caught — those indicate the wizard cannot safely
    persist any subsequent key either and should propagate.

    ``hermes_home`` may be supplied by plugin ``post_setup`` hooks that
    already received an explicit home directory (e.g. a non-default
    profile). It is applied through the context-local Hermes home override
    so ``save_env_value`` still owns the validation, sanitization, and
    atomic-write path without mutating global ``os.environ``.
    """
    from hermes_cli.config import save_env_value
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(hermes_home) if hermes_home is not None else None
    try:
        for key, val in env_writes.items():
            try:
                save_env_value(key, val)
            except ValueError as exc:
                print(f"  Skipping {key}: {exc}")
    finally:
        if token is not None:
            reset_hermes_home_override(token)


def _mark(enabled) -> str:
    return "enabled ✓" if enabled else "disabled ✗"


def _print_installed_providers(providers: list, selected: str) -> None:
    """The ``Installed plugins`` list. A turned-off one shows its notice, unless it is the selected one,
    whose notice the status already printed."""
    turned_off = _turned_off_providers()
    if providers or turned_off:
        print("\n  Installed plugins:")
    for name, desc, _ in providers:
        print(f"    • {name}  ({desc}){' ← active' if name == selected else ''}")
    for name, notice in turned_off:
        print(f"    • {name}  (turned off)")
        if name != selected:
            print(f"      {notice}")


def cmd_status(args) -> None:
    """Show current memory provider config."""
    from hermes_cli.config import load_config

    config = load_config()
    mem_config = config.get("memory", {})
    provider_name = mem_config.get("provider", "")

    # Memory tool enablement for the CLI platform via the canonical resolver, respecting the
    # check_fn gate when both stores are disabled.
    from tools.toolsets import _get_platform_tools
    from tools.memory_tool import check_memory_requirements
    cli_tools = _get_platform_tools(config, "cli", include_default_mcp_servers=False)
    memory_tool_enabled = ("memory" in cli_tools) and check_memory_requirements()

    print("\nMemory status\n" + "─" * 40)
    print("  Built-in (MEMORY.md / USER.md):")
    print(f"    Memory injection:   {_mark(mem_config.get('memory_enabled', True))}")
    print(f"    User profile:       {_mark(mem_config.get('user_profile_enabled', True))}")
    print(f"    Memory tool:        {_mark(memory_tool_enabled)}")
    print(f"  Provider:  {provider_name or '(none — built-in only)'}")

    providers = _get_available_providers()
    match = _find_provider(providers, provider_name)
    provider = match[2] if match else None

    if provider_name:
        provider_config = mem_config.get(provider_name, {})
        display_config = provider_config
        if provider and hasattr(provider, "get_status_config"):
            try:
                display_config = provider.get_status_config(provider_config)
            except Exception as e:
                display_config = dict(provider_config) if isinstance(provider_config, dict) else provider_config
                if isinstance(display_config, dict):
                    display_config["status_config_error"] = str(e)
        if display_config:
            print(f"\n  {provider_name} config:")
            for key, val in display_config.items():
                print(f"    {key}: {val}")

        from plugins.memory import missing_dependencies_notice, parked_provider_notice
        parked = parked_provider_notice(provider_name)
        missing = missing_dependencies_notice(provider_name)
        if parked:
            print(f"\n  Plugin:    turned off ✗\n  {parked}")
        elif missing and not (provider and provider.is_available()):
            print(f"\n  Plugin:    installed, dependencies missing ✗\n  {missing}")
        elif provider:
            print("\n  Plugin:    installed ✓")
            if provider.is_available():
                print("  Status:    available ✓")
            else:
                print("  Status:    not available ✗")
                # All fields with env_var (secret and non-secret)
                required_fields = [f for f in _schema_of(provider) if f.get("env_var")]
                if required_fields:
                    print("  Missing:")
                    for f in required_fields:
                        env_var = f.get("env_var", "")
                        url = f.get("url", "")
                        is_set = bool(os.environ.get(env_var))
                        line = f"    {'✓' if is_set else '✗'} {env_var}"
                        if url and not is_set:
                            line += f"  → {url}"
                        print(line)
                print("  Note: systemd/gateway services do not inherit ~/.hermes/.env —")
                print("        set any variables above in the service environment.")
        else:
            print("\n  Plugin:    NOT installed ✗")
            install = _catalog_install_hint(provider_name)
            if install:
                print(f"  Install it with: {install}")
            else:
                print(f"  Install the '{provider_name}' memory plugin to ~/.hermes/plugins/")

    _print_installed_providers(providers, provider_name)
    print()


def memory_command(args) -> None:
    """Route memory subcommands."""
    if getattr(args, "memory_command", None) == "setup":
        from pm.package import InstallError

        provider = getattr(args, "provider", None)
        try:
            if provider:
                cmd_setup_provider(provider)
            else:
                cmd_setup(args)
        except InstallError as exc:
            print(f"Memory setup failed: {exc}", file=sys.stderr)
            print("Correct the dependency error and retry setup.", file=sys.stderr)
            raise SystemExit(1) from exc
    else:
        cmd_status(args)
