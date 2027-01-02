"""Status command for hermes CLI."""

import json
import os
import re
import shutil
import sys
import time
import importlib.util
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).parent.parent.resolve()

from hermes_cli.auth import AuthError, resolve_provider
from hermes_cli.colors import Colors, color
from hermes_cli.config import get_env_path, get_env_value, get_hermes_home, load_config
from hermes_cli.models import provider_label
from hermes_cli.runtime_provider import resolve_requested_provider
from hermes_cli.vercel_auth import describe_vercel_auth
from hermes_cli.status_auth import (  # renderers wired into _SECTIONS below
    _render_api_keys, _render_apikey_providers, _render_auth_providers, _render_nous_gateway)
from hermes_constants import OPENROUTER_MODELS_URL
from hermes_constants import is_termux as _is_termux


def check_mark(ok: bool) -> str:
    return color("✓", Colors.GREEN) if ok else color("✗", Colors.RED)


def _section(title: str) -> None:
    """Print a blank line followed by a bold cyan ``◆`` section heading."""
    print()
    print(color(f"◆ {title}", Colors.CYAN, Colors.BOLD))


# SGR escapes only (``\x1b[...m``): they never contain whitespace, so word-wrapping a
# colored string on spaces can never split one in half.
_ANSI_SGR_RE = re.compile(r"\x1b\[[0-9;]*m")
# Splitter that preserves SGR escapes when slicing by display width.
_ANSI_SGR_SPLIT_RE = re.compile(r"(\x1b\[[0-9;]*m)")

# Minimum preferred wrap width for value column (never exceed actual available budget).
_MIN_WRAP_WIDTH = 12

try:
    from wcwidth import wcwidth as _wcwidth, wcswidth as _wcswidth
except Exception:  # pragma: no cover - wcwidth is a project dependency
    _wcwidth = None
    _wcswidth = None

import unicodedata as _unicodedata


def _char_cell_width(ch: str) -> int:
    if _wcwidth is not None:
        width = _wcwidth(ch)
        if width < 0:
            # Match agent.markdown_tables: unknown/control widths count as zero.
            return 0
        return width
    # Fallback: approximate terminal cell width without wcwidth.
    if not ch:
        return 0
    if _unicodedata.combining(ch):
        return 0
    if _unicodedata.category(ch) == "Cf":
        return 0
    eaw = _unicodedata.east_asian_width(ch)
    if eaw in ("F", "W"):
        return 2
    return 1


def _visible_len(text: str) -> int:
    """Display-cell width of *text* (SGR escapes carry zero width)."""
    clean = _ANSI_SGR_RE.sub("", text)
    if _wcswidth is not None:
        width = _wcswidth(clean)
        if width >= 0:
            return width
    return sum(_char_cell_width(ch) for ch in clean)


def _slice_by_cells(text: str, max_cells: int):
    """Split *text* into (head, tail) where head fits within *max_cells* display cells.

    Never splits an ANSI SGR escape sequence. Always consumes at least one visible
    character to guarantee progress on narrow budgets/wide glyphs.
    """
    if max_cells <= 0:
        return "", text
    used = 0
    out = []
    idx = 0
    consumed_any_visible = False
    for part in _ANSI_SGR_SPLIT_RE.split(text):
        if not part:
            continue
        if _ANSI_SGR_SPLIT_RE.fullmatch(part):
            out.append(part)
            idx += len(part)
            continue
        for ch in part:
            ch_w = _char_cell_width(ch)
            if used + ch_w > max_cells and consumed_any_visible:
                return "".join(out), text[idx:]
            out.append(ch)
            idx += len(ch)
            used += ch_w
            consumed_any_visible = True
    return "".join(out), text[idx:]


def _hard_wrap_token(token: str, available: int):
    """Break a single overlong token into display-width-safe chunks."""
    chunks = []
    rest = token
    limit = max(1, available)
    while rest:
        if _visible_len(rest) <= limit:
            chunks.append(rest)
            break
        head, tail = _slice_by_cells(rest, limit)
        if not head:  # pragma: no cover - defensive
            chunks.append(rest)
            break
        chunks.append(head)
        rest = tail
    return chunks or [token]


def _terminal_columns(default: int = 80) -> int:
    # COLUMNS is respected by shutil.get_terminal_size() on POSIX but not on Windows.
    # Honor it when explicitly set so narrow-terminal tests/overrides work everywhere.
    env_cols = os.environ.get("COLUMNS")
    if env_cols:
        try:
            val = int(env_cols)
            if val > 0:
                return val
        except Exception:
            pass
    try:
        return shutil.get_terminal_size().columns
    except Exception:
        return default


def _print_wrapped(prefix: str, prefix_width: int, text: str) -> None:
    """Print ``prefix + text``, wrapping at the terminal width with a hanging indent.

    Wrapping is measured on display-cell width so wide characters and SGR-colored values
    stay aligned. Fitting values are printed verbatim (no whitespace collapsing). Oversized
    tokens are hard-broken without splitting ANSI SGR escapes (#109625).
    """
    text = "" if text is None else str(text)
    term_cols = _terminal_columns()
    available = term_cols - prefix_width
    if available < 1:
        available = max(1, min(_MIN_WRAP_WIDTH, term_cols))
    if _visible_len(text) <= available:
        print(f"{prefix}{text}")
        return
    # Preserve whitespace runs when wrapping: split into space/non-space tokens.
    tokens = re.findall(r"\S+|\s+", text)
    if not tokens:
        print(prefix)
        return
    lines = []
    current = ""
    used = 0
    for token in tokens:
        token_width = _visible_len(token)
        if token_width > available and not token.isspace():
            if current:
                # Preserve any trailing whitespace before an oversized token.
                lines.append(current)
                current = ""
                used = 0
            chunks = _hard_wrap_token(token, available)
            for chunk in chunks[:-1]:
                lines.append(chunk)
            last = chunks[-1]
            current = last
            used = _visible_len(last)
            continue
        if current and used + token_width > available:
            lines.append(current.rstrip())
            # drop leading whitespace on wrapped continuation
            if token.isspace():
                current = ""
                used = 0
                continue
            token = token.lstrip(" ")
            if not token:
                current = ""
                used = 0
                continue
            token_width = _visible_len(token)
            if token_width > available:
                chunks = _hard_wrap_token(token, available)
                for chunk in chunks[:-1]:
                    lines.append(chunk)
                last = chunks[-1]
                current = last
                used = _visible_len(last)
                continue
            current = token
            used = token_width
        else:
            # avoid leading whitespace at line start
            if not current and token.isspace():
                continue
            current += token
            used += token_width
    if current:
        if current.strip():
            lines.append(current.rstrip())
        elif not lines:
            lines.append(current.rstrip())
    hanging = " " * prefix_width
    if not lines:
        print(prefix)
        return
    print(f"{prefix}{lines[0]}")
    for line in lines[1:]:
        print(f"{hanging}{line}")


def _print_line(text: str = "") -> None:
    """Print a line, wrapping to terminal width when it would overflow."""
    text = "" if text is None else str(text)
    if not text:
        print()
        return
    width = max(_terminal_columns(), _MIN_WRAP_WIDTH)
    if _visible_len(text) <= width:
        print(text)
        return
    _print_wrapped("", 0, text)


def _row(name: str, ok: bool, text: str, width: int = 12, sep: str = "  ") -> None:
    """Print one ``name  ✓/✗ text`` status row, wrapped to the terminal width."""
    prefix = f"  {name:<{width}}{sep}{check_mark(ok)} "
    _print_wrapped(prefix, _visible_len(prefix), text)


def _detail(label: str, value) -> None:
    """Print an indented ``label: value`` detail line under a status row."""
    _kv(label, value, "    ", 12)


def _kv(label: str, value, indent: str = "  ", width: int = 14) -> None:
    """Print a ``  Label:        value`` line (label padded to the 14-col status layout),
    wrapped to the terminal width with the continuation aligned under the value."""
    prefix = f"{indent}{label:<{width}}"
    _print_wrapped(prefix, _visible_len(prefix), str(value))


def _kv_flag(label: str, ok, on: str, off: str) -> None:
    """``_kv`` with a ✓/✗ mark followed by ``on`` or ``off`` text."""
    _kv(label, f"{check_mark(bool(ok))} {on if ok else off}")


def _configured(ok) -> str:
    return "configured" if ok else "not configured"


def _first_env_value(names) -> str:
    """Return the first non-empty env value among ``names`` (a str or tuple of names)."""
    return next((v for v in (get_env_value(n) or "" for n in ((names,) if isinstance(names, str) else names)) if v), "")


def _configured_model_label(config: dict) -> str:
    """Return the configured default model from config.yaml."""
    model_cfg = config.get("model")
    if isinstance(model_cfg, dict):
        model_cfg = model_cfg.get("default") or model_cfg.get("name") or ""
    return (model_cfg.strip() if isinstance(model_cfg, str) else "") or "(not set)"


def _effective_provider_label() -> str:
    """Return the provider label matching current CLI runtime resolution."""
    requested = resolve_requested_provider()
    try:
        effective = resolve_provider(requested)
    except AuthError:
        effective = requested or "auto"

    if effective == "openrouter":
        # A custom endpoint may live in config.yaml (model.base_url, the canonical location) or
        # the legacy OPENAI_BASE_URL env var; either way labeling it "OpenRouter" is misleading.
        try:
            model_cfg = load_config().get("model")
        except Exception:
            model_cfg = None
        config_base_url = (model_cfg.get("base_url") or "").strip() if isinstance(model_cfg, dict) else ""
        if config_base_url or get_env_value("OPENAI_BASE_URL"):
            effective = "custom"
    return provider_label(effective)


def _estop_status_line():
    """One-line pause banner for `hermes status`, or None when not paused."""
    try:
        from agent.estop import get_state
    except ImportError:
        return None
    state = get_state()
    if state is None:
        return None
    reason = state.get("reason")
    return f"⏸️  PAUSED (global emergency stop{f' — reason: {reason}' if reason else ''}; `hermes resume` to lift)"


# --- Data tables driving the per-section renderers -------------------------

# Simple env-driven terminal backends: (label, env var, default, empty-counts-as-unset).
_TERMINAL_ENV_ROWS = {
    "ssh": (("SSH Host:", "TERMINAL_SSH_HOST", "(not set)", True), ("SSH User:", "TERMINAL_SSH_USER", "(not set)", True)),
    "docker": (("Docker Image:", "TERMINAL_DOCKER_IMAGE", "python:3.11-slim", False),),
    "daytona": (("Daytona Image:", "TERMINAL_DAYTONA_IMAGE", "nikolaik/python-nodejs:python3.11-nodejs20", False),),
}

_PLATFORMS = {  # name -> (token env var, home-channel env var or None)
    "Telegram": ("TELEGRAM_BOT_TOKEN", "TELEGRAM_HOME_CHANNEL"),
    "Discord": ("DISCORD_BOT_TOKEN", "DISCORD_HOME_CHANNEL"), "WhatsApp": ("WHATSAPP_ENABLED", None),
    "Signal": ("SIGNAL_HTTP_URL", "SIGNAL_HOME_CHANNEL"),
    "Slack": ("SLACK_BOT_TOKEN", None), "Email": ("EMAIL_ADDRESS", "EMAIL_HOME_ADDRESS"),
    "SMS": ("TWILIO_ACCOUNT_SID", "SMS_HOME_CHANNEL"), "DingTalk": ("DINGTALK_CLIENT_ID", None),
    "Feishu": ("FEISHU_APP_ID", "FEISHU_HOME_CHANNEL"), "WeCom": ("WECOM_BOT_ID", "WECOM_HOME_CHANNEL"),
    "WeCom Callback": ("WECOM_CALLBACK_CORP_ID", None), "Weixin": ("WEIXIN_ACCOUNT_ID", "WEIXIN_HOME_CHANNEL"),
    "BlueBubbles": ("BLUEBUBBLES_SERVER_URL", "BLUEBUBBLES_HOME_CHANNEL"), "QQBot": ("QQ_APP_ID", "QQ_HOME_CHANNEL"),
    "Yuanbao": ("YUANBAO_APP_ID", "YUANBAO_HOME_CHANNEL")}

# Gateway manager label when the runtime snapshot is unavailable, keyed by platform.
_GATEWAY_FALLBACK = {"termux": ("unknown", "Termux / manual process"), "linux": ("unknown", "systemd/manual"),
                     "darwin": ("unknown", "launchd")}


def _banner(lines, *styles) -> None:
    """Blank line, then each line in ``styles`` (wrapped to terminal width)."""
    _print_line()
    for line in lines:
        _print_line(color(line, *styles))


def _render_header(ctx):
    inner = max(20, min(58, _terminal_columns() - 2))
    title = " ⚡ Hermes Agent Status "
    fill = max(0, inner - _visible_len(title))
    left = fill // 2
    right = fill - left
    top = "┏" + ("━" * inner) + "┓"
    mid = "┃" + (" " * left) + title + (" " * right) + "┃"
    bot = "┗" + ("━" * inner) + "┛"
    _banner((top, mid, bot), Colors.CYAN)
    paused = _estop_status_line()
    if paused:
        _banner((paused,), Colors.YELLOW, Colors.BOLD)


def _render_environment(ctx):
    _section("Environment")
    _kv("Project:", PROJECT_ROOT)
    _kv("Python:", sys.version.split()[0])
    _kv_flag(".env file:", get_env_path().exists(), "exists", "not found")
    try:
        ctx.config = load_config()
    except Exception:
        ctx.config = {}
    _kv("Model:", _configured_model_label(ctx.config))
    _kv("Provider:", _effective_provider_label())


def _render_terminal(ctx):
    _section("Terminal Backend")
    terminal_cfg = ctx.config.get("terminal", {}) if isinstance(ctx.config.get("terminal"), dict) else {}
    terminal_env = os.getenv("TERMINAL_ENV", "") or terminal_cfg.get("backend", "local")
    _kv("Backend:", terminal_env)
    if terminal_env in _TERMINAL_ENV_ROWS:
        for label, var, default, empty_is_unset in _TERMINAL_ENV_ROWS[terminal_env]:
            value = (os.getenv(var, "") or default) if empty_is_unset else os.getenv(var, default)
            _kv(label, value, indent="  ", width=14)
    elif terminal_env == "vercel_sandbox":
        persist = os.getenv("TERMINAL_CONTAINER_PERSISTENT")
        persist_enabled = (bool(terminal_cfg.get("container_persistent", True)) if persist is None
                           else persist.lower() in {"1", "true", "yes", "on"})
        auth_status = describe_vercel_auth()
        _kv("Runtime:", os.getenv('TERMINAL_VERCEL_RUNTIME') or terminal_cfg.get('vercel_runtime') or 'node24')
        _kv_flag("SDK:", importlib.util.find_spec("vercel") is not None, "installed",
                 "missing (install: pip install 'hermes-agent[vercel]')")
        _kv("Auth:", f"{check_mark(auth_status.ok)} {auth_status.label}")
        for line in auth_status.detail_lines:
            _kv("Auth detail:", line)
        _kv("Persistence:", 'snapshot filesystem' if persist_enabled else 'ephemeral filesystem')
        _kv("Processes:", "live processes do not survive cleanup, snapshots, or sandbox recreation")
    else:
        # Plugin-registered terminal backends: show availability via the provider's doctor rows
        # (fail-soft — never break `hermes status`).
        try:
            from hermes_cli.plugins import discover_plugins
            discover_plugins()
            from agent.terminal_env_registry import get_provider
            provider = get_provider(terminal_env)
            if provider is not None:
                for ok, label, text in provider.doctor_checks():
                    prefix = f"  {label}: {check_mark(bool(ok))} "
                    _print_wrapped(prefix, _visible_len(prefix), str(text))
        except Exception:
            pass
    _kv_flag("Sudo:", os.getenv("SUDO_PASSWORD", ""), "enabled", "disabled")


def _render_platforms(ctx):
    _section("Messaging Platforms")
    for name, (token_var, home_var) in _PLATFORMS.items():
        has_token = bool(os.getenv(token_var, ""))
        home_channel = os.getenv(home_var, "") if home_var else ""
        _row(name, has_token, _configured(has_token) + (f" (home: {home_channel})" if home_channel else ""))

    try:  # Plugin-registered platforms
        from gateway.platform_registry import platform_registry
        for entry in platform_registry.plugin_entries():
            # Per-entry guard: one raising probe must not abort the listing of every remaining
            # plugin platform (matches the other check_fn sites).
            try:
                configured = bool(entry.check_fn())
            except Exception:
                configured = False
            _row(entry.label, configured, f"{_configured(configured)} (plugin)")
    except Exception:
        pass


def _render_gateway(ctx):
    _section("Gateway Service")
    try:
        from hermes_cli.gateway import (
            get_gateway_runtime_snapshot, _format_gateway_pids, named_profile_served_by_running_multiplexer)
        from hermes_cli.gateway_multiplex_served import multiplexer_served_secondaries
        snapshot = get_gateway_runtime_snapshot()
        # A satellite profile has no gateway.pid of its own; the default multiplexer is its live process.
        if not snapshot.running and named_profile_served_by_running_multiplexer():
            _kv_flag("Status:", True, "running (via the default-profile multiplexer)", "stopped")
            _kv("Manage with:", "hermes gateway status   # from the default profile")
            return
        _kv_flag("Status:", snapshot.running, "running", "stopped")
        _kv("Manager:", snapshot.manager)
        if snapshot.gateway_pids:
            _kv("PID(s):", _format_gateway_pids(snapshot.gateway_pids))
        if snapshot.running and (served := multiplexer_served_secondaries()):
            _kv("Serves:", ", ".join(served))
            from hermes_cli.gateway_multiplex_served import served_profile_ingress_urls
            for name, per_platform in sorted(served_profile_ingress_urls().items()):
                for platform, url in sorted(per_platform.items()):
                    _kv(f"  {name}/{platform}:", url)
        if snapshot.has_process_service_mismatch:
            _kv("Service:", "installed but not managing the current running gateway")
        elif _is_termux() and not snapshot.gateway_pids:
            _kv("Start with:", "hermes gateway")
            _kv("Note:", "Android may stop background jobs when Termux is suspended")
        elif snapshot.service_installed and not snapshot.service_running:
            _kv("Service:", "installed but stopped")
    except Exception:
        platform = "termux" if _is_termux() else "linux" if sys.platform.startswith("linux") else sys.platform
        status_text, manager = _GATEWAY_FALLBACK.get(platform, ("N/A", "(not supported on this platform)"))
        _kv("Status:", color(status_text, Colors.DIM))
        _kv("Manager:", manager)


def _load_json(path: Path, encoding: str = "utf-8"):
    with open(path, encoding=encoding) as f:
        return json.load(f)


def _render_cron(ctx):
    _section("Scheduled Jobs")
    jobs_file = get_hermes_home() / "cron" / "jobs.json"
    if not jobs_file.exists():
        _kv("Jobs:", 0)
        return
    try:
        # utf-8-sig: same dialect as cron/jobs.load_jobs — Windows editors may leave a UTF-8 BOM
        # that plain utf-8 json.load rejects.
        jobs = _load_json(jobs_file, "utf-8-sig").get("jobs", [])
        _kv("Jobs:", f"{sum(1 for j in jobs if j.get('enabled', True))} active, {len(jobs)} total")
    except Exception:
        _kv("Jobs:", "(error reading jobs file)")


def _render_sessions(ctx):
    _section("Sessions")
    # Gateway session count: state.db is the source of truth; fall back to sessions.json for
    # pre-migration installs.
    try:
        from hermes_state import SessionDB
        db = SessionDB()
        try:
            gateway_rows = db.list_gateway_sessions(active_only=True) or []
        finally:
            db.close()
    except Exception:
        gateway_rows = []

    if gateway_rows:
        _kv("Active:", f"{len(gateway_rows)} session(s)")
        freshest = max((float(r.get("last_active") or 0) for r in gateway_rows), default=0.0)
        if freshest > 0:
            from hermes_cli.timefmt import relative_time
            _kv("Last activity:", relative_time(freshest).strip())
    elif not (sessions_file := get_hermes_home() / "sessions" / "sessions.json").exists():
        _kv("Active:", 0)
    else:
        try:
            data = _load_json(sessions_file)
            entries = [k for k in data if not str(k).startswith("_")] if isinstance(data, dict) else []
            _kv("Active:", f"{len(entries)} session(s)")
        except Exception:
            _kv("Active:", "(error reading sessions file)")

    # Slot usage, only when max_concurrent_sessions is set. The cap is shared across CLI,
    # desktop/TUI and the messaging gateway, so the surface that gets rejected is rarely the one
    # holding the slots — without this the only way to find out is reading
    # runtime/active_sessions.json by hand.
    try:
        from hermes_cli.active_sessions import (
            active_session_registry_snapshot, format_age, resolve_max_concurrent_sessions)
        cap = resolve_max_concurrent_sessions(ctx.config)
    except Exception:
        cap = None
    if cap:
        try:
            held = active_session_registry_snapshot()
        except Exception:
            held = []
        _kv("Slots:", color(f"{len(held)}/{cap} in use", Colors.YELLOW if len(held) >= cap else Colors.GREEN))
        now = time.time()
        for entry in sorted(held, key=lambda e: e.get("started_at") or 0):
            age = format_age(now - float(entry.get("started_at") or now))
            line = f"{entry.get('surface') or 'unknown':<17} {entry.get('session_id') or '?':<24} {age}"
            _print_wrapped(" " * 16, 16, line)


def _render_deep(ctx):
    if not ctx.deep:
        return
    _section("Deep Checks")
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "")
    if openrouter_key:
        try:
            import httpx
            response = httpx.get(OPENROUTER_MODELS_URL, headers={"Authorization": f"Bearer {openrouter_key}"}, timeout=10)
            _kv_flag("OpenRouter:", response.status_code == 200, "reachable", f"error ({response.status_code})")
        except Exception as e:
            _kv("OpenRouter:", f"{check_mark(False)} error: {e}")
    try:  # gateway port, informational: in use == gateway likely running
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        port_in_use = sock.connect_ex(('127.0.0.1', 18789)) == 0
        sock.close()
        _kv("Port 18789:", 'in use' if port_in_use else 'available')
    except OSError:
        pass


def _render_footer(ctx):
    rule_width = max(10, min(60, _terminal_columns()))
    _banner(("─" * rule_width, "  Run 'hermes doctor' for detailed diagnostics", "  Run 'hermes setup' to configure"),
            Colors.DIM)
    print()


# Print order of `hermes status`; each renderer takes the shared _StatusContext.
_SECTIONS = (
    _render_header, _render_environment, _render_api_keys, _render_auth_providers, _render_nous_gateway,
    _render_apikey_providers, _render_terminal, _render_platforms, _render_gateway, _render_cron,
    _render_sessions, _render_deep, _render_footer)


def show_status(args):
    """Show status of all Hermes Agent components."""
    # Shared by section renderers: config, --deep, and the Nous login facts Auth Providers derives
    # for the later Nous Tool Gateway section.
    ctx = SimpleNamespace(deep=getattr(args, 'deep', False), config={}, nous_logged_in=False,
                          nous_inference_present=False, nous_account_info=None)
    for render in _SECTIONS:
        render(ctx)


# ---- BEGIN PLUGIN-COMPAT (revert-scheduled; see COMPAT_MANIFEST.md) ----
# Names external plugins imported from this module before the Sep 2026 decomposition.
# Internal code MUST NOT use these (scripts/check_compat_pointers.py fails CI if it does).
# The whole block is removed by reverting the commit that added it.
import subprocess  # noqa: F401,E402


_PLUGIN_COMPAT_LAZY = {
    'format_nous_portal_entitlement_message': ('hermes_cli.nous_account', 'format_nous_portal_entitlement_message'),
    'get_nous_portal_account_info': ('hermes_cli.nous_account', 'get_nous_portal_account_info'),
    'get_nous_subscription_features': ('hermes_cli.nous_subscription', 'get_nous_subscription_features'),
    'managed_nous_tools_enabled': ('tools.tool_backend_helpers', 'managed_nous_tools_enabled'),
    'redact_key': ('hermes_cli.config', 'redact_key'),
}


def __getattr__(name):  # PEP 562 — lazy so no import cycles
    target = _PLUGIN_COMPAT_LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    from hermes_cli.plugin_compat import warn_once
    warn_once(__name__, name, *target)
    return getattr(importlib.import_module(target[0]), target[1])
# ---- END PLUGIN-COMPAT ----
