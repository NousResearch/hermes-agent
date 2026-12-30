"""``hermes doctor`` — diagnose (and with --fix, repair) a Hermes install.

``run_doctor`` walks ``DOCTOR_CHECKS`` in order; each check prints its own rows and returns a ``Finding``.
Check bodies live in the ``doctor_*`` siblings.
"""

import os
import sys

from hermes_cli.config import get_env_path, get_hermes_home, get_project_root
from hermes_cli.env_loader import load_hermes_dotenv
from hermes_constants import display_hermes_home

PROJECT_ROOT = get_project_root()
HERMES_HOME = get_hermes_home()
_DHH = display_hermes_home()  # user-facing display path (e.g. ~/.hermes or ~/.hermes/profiles/coder)

# Load environment variables from ~/.hermes/.env so API key checks work
_env_path = get_env_path()
load_hermes_dotenv(hermes_home=_env_path.parent, project_env=PROJECT_ROOT / ".env")

from hermes_cli.colors import Colors, color
from hermes_cli.doctor_report import Finding, _section, check_bool, check_info, doctor_check, warn_on_error
from hermes_cli.doctor_connectivity import (
    _has_healthy_oauth_fallback_for_apikey_provider, bedrock_is_configured_provider, build_probes, run_probes,
)
from hermes_cli.doctor_tools import _safe_which

from hermes_cli.doctor_config import (
    _check_config_drift,
    _check_config_file,
    _check_dashboard_sign_in,
    _check_env_file,
    _check_mcp_security,
    _check_relay_plugins,
    _check_xai_retirement,
    _check_retired_primary_model,
    _check_retired_session_reset,
)
from hermes_cli.doctor_platform import (
    _check_certificates,
    _check_command_installation,
    _check_windows_profile_home_leftovers,
    _check_gateway_supervision,
    _check_python_environment,
    _check_required_packages,
    _check_security_advisories,
    _check_web_dashboard_import,
)
from hermes_cli.doctor_web_surface import _check_web_surface
from hermes_cli.doctor_tools import (
    _check_git_and_rg,
    _check_node_and_browser,
    _check_npm_audit,
    _check_terminal_backend,
    _check_tool_availability,
)
from hermes_cli.doctor_state import (
    _check_checkpoint_store,
    _check_cron_store,
    _check_directory_structure,
    _check_memory_provider,
    _check_plugins_disabled_by_update,
    _check_plugins_in_both_lists,
    _check_shadowed_bundled_plugins,
    _check_profiles,
    _check_skills_hub,
    _check_state_db,
)


def _normalize_routing_provider(raw: object) -> str:
    """Resolve a configured provider name/alias to its canonical provider ID."""
    if not isinstance(raw, str):
        return ""
    key = raw.strip().lower()
    if not key or key == "auto":
        return ""
    try:
        from hermes_cli.auth import _PROVIDER_ALIASES
        if key in _PROVIDER_ALIASES:
            return _PROVIDER_ALIASES[key]
    except Exception:
        pass
    try:
        from hermes_cli.providers import normalize_provider
        return normalize_provider(key)
    except Exception:
        return key


def _configured_oauth_providers() -> set[str]:
    """Return canonical provider IDs referenced in config.yaml routing."""
    try:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.config_effective import load_user_config_effective
        config_path = HERMES_HOME / "config.yaml"
        cfg = (load_user_config_effective(config_path) if config_path.exists() else load_config_readonly()) or {}
    except Exception:
        return set()
    if not isinstance(cfg, dict):
        return set()

    found: set[str] = set()

    def _add(val: object) -> None:
        canon = _normalize_routing_provider(val)
        if canon:
            found.add(canon)

    def _add_fallbacks(entries: object) -> None:
        if not isinstance(entries, list):
            return
        for entry in entries:
            if isinstance(entry, dict):
                _add(entry.get("provider"))
            elif isinstance(entry, str):
                _add(entry)

    model = cfg.get("model")
    if isinstance(model, dict):
        _add(model.get("provider"))
    _add_fallbacks(cfg.get("fallback_providers"))

    aux = cfg.get("auxiliary")
    if isinstance(aux, dict):
        for task_cfg in aux.values():
            if isinstance(task_cfg, dict):
                _add(task_cfg.get("provider"))
                _add_fallbacks(task_cfg.get("fallback_providers"))

    delegation = cfg.get("delegation")
    if isinstance(delegation, dict):
        _add(delegation.get("provider"))
        _add_fallbacks(delegation.get("fallback_providers"))
        backends = delegation.get("backends")
        if isinstance(backends, dict):
            for backend_cfg in backends.values():
                if isinstance(backend_cfg, dict):
                    _add(backend_cfg.get("provider"))

    return found


def _should_show_oauth_row(provider_id: str, status: dict, configured: set[str]) -> bool:
    """Show an OAuth provider row only when configured in routing or holding non-anonymous state/errors."""
    if provider_id in configured:
        return True
    if not isinstance(status, dict) or not status:
        return False
    is_anonymous = provider_id == "nous" and (
        status.get("auth_method") == "anonymous" or bool(status.get("free_tier"))
    )
    if is_anonymous:
        return bool(status.get("error") or status.get("relogin_required") or status.get("error_code"))
    return any(
        status.get(k)
        for k in (
            "logged_in",
            "error",
            "relogin_required",
            "error_code",
            "expires_at",
            "access_expires_at",
            "agent_key_expires_at",
            "has_refresh_token",
        )
    )


@doctor_check()
def _check_auth_providers(should_fix: bool, f: Finding) -> None:
    """Refresh-free OAuth status snapshot (doctor must never trigger a token refresh)."""
    configured = _configured_oauth_providers()
    printed_header = False

    def _ensure_header() -> None:
        nonlocal printed_header
        if not printed_header:
            _section("Auth Providers")
            printed_header = True

    with warn_on_error("Auth provider status", "(could not check: {e})"):
        from hermes_cli.auth import get_nous_auth_status_local, get_codex_auth_status, get_minimax_oauth_auth_status
        nous_status = get_nous_auth_status_local()
        if _should_show_oauth_row("nous", nous_status, configured):
            _ensure_header()
            _login_row("Nous Portal auth", nous_status)
        codex_status = get_codex_auth_status()
        if _should_show_oauth_row("openai-codex", codex_status, configured):
            _ensure_header()
            # Native OAuth is Hermes' own device-code flow; the Codex CLI only imports existing ~/.codex/auth.json
            # tokens, so the hint sits under the Codex row (not as another provider's remedy).
            if not _login_row("OpenAI Codex auth", codex_status, show_error=True) and not _safe_which("codex"):
                check_info("codex CLI not installed (optional — only required to import tokens from an existing Codex CLI login)")
        minimax_status = get_minimax_oauth_auth_status()
        if _should_show_oauth_row("minimax-oauth", minimax_status, configured):
            _ensure_header()
            _login_row("MiniMax OAuth", minimax_status, f"(logged in, region={minimax_status.get('region', 'global')})")
    with warn_on_error(""):  # xAI OAuth separately, so an import failure cannot disrupt the rows already printed
        from hermes_cli.auth import get_xai_oauth_auth_status
        xai_status = get_xai_oauth_auth_status() or {}
        if _should_show_oauth_row("xai-oauth", xai_status, configured):
            _ensure_header()
            _login_row("xAI OAuth", xai_status, show_error=True)


def _login_row(label: str, status: dict, ok_detail: str = "(logged in)", show_error: bool = False) -> bool:
    """ok/warn row for an OAuth status dict; with show_error, its ``error`` hint prints under a not-logged-in row."""
    logged_in = check_bool(status.get("logged_in"), (label, ok_detail), (label, "(not logged in)"))
    if not logged_in and show_error and status.get("error"):
        check_info(status["error"])
    return logged_in


@doctor_check()
def _check_api_connectivity(should_fix: bool, f: Finding) -> None:
    """Parallel HTTP/SDK probes for every configured provider; results printed in submission order."""
    probes = build_probes()
    # Single status line so users see something happening; ``\r`` clears it once results land.
    print(f"  {color(f'Running {len(probes)} connectivity checks in parallel…', Colors.DIM)}", end="", flush=True)
    # IMDS stays off (a multi-second timeout off EC2) unless Bedrock is the provider or a fallback: an EC2 instance
    # role is then the credential, and a credential from env or a profile is found before boto3 ever asks IMDS.
    results = run_probes(probes, aws_imds=bedrock_is_configured_provider())
    print("\r" + " " * 70 + "\r", end="")
    for r in results:
        for glyph, label, detail in r.lines:
            print(f"  {glyph} {label}" + (f" {detail}" if detail else ""))
        if r.issues and not _has_healthy_oauth_fallback_for_apikey_provider(r.label):
            f.issues.extend(r.issues)


# Ordered (section title, check). None title = check prints its own header (or none); order is user-visible.
DOCTOR_CHECKS = (
    ('Security Advisories', _check_security_advisories), ('MCP Server Security', _check_mcp_security),
    ('Python Environment', _check_python_environment), ('SSL / CA Certificates', _check_certificates),
    ('Required Packages', _check_required_packages), (None, _check_web_dashboard_import),
    ('Configuration Files', _check_env_file),
    (None, _check_config_file), (None, _check_config_drift),
    ('Retired Model', _check_retired_primary_model),
    ('xAI Model Retirement (May 15, 2026)', _check_xai_retirement),
    ('Session Reset (timers removed Sep 7, 2026)', _check_retired_session_reset),
    (None, _check_auth_providers), ('Dashboard Sign-in', _check_dashboard_sign_in),
    ('Directory Structure', _check_directory_structure), (None, _check_state_db), (None, _check_cron_store),
    (None, _check_checkpoint_store),
    (None, _check_gateway_supervision), ('Web Surface & Sessions', _check_web_surface),
    (None, _check_command_installation), (None, _check_windows_profile_home_leftovers),
    ('External Tools', _check_git_and_rg), (None, _check_terminal_backend), (None, _check_node_and_browser),
    (None, _check_npm_audit), ('API Connectivity', _check_api_connectivity),
    ('Tool Availability', _check_tool_availability), ('Skills Hub', _check_skills_hub),
    ('Memory Provider', _check_memory_provider), (None, _check_plugins_disabled_by_update),
    (None, _check_plugins_in_both_lists), (None, _check_shadowed_bundled_plugins),
    ('NeMo Relay Plugins', _check_relay_plugins),
    (None, _check_profiles),
)


def _ack_advisory(ack_target: str) -> None:
    """`hermes doctor --ack <id>`: persist the ack and return without running diagnostics."""
    from hermes_cli.security_advisories import ADVISORIES, ack_advisory
    valid_ids = {a.id for a in ADVISORIES}
    if ack_target not in valid_ids:
        print(color(f"Unknown advisory ID: {ack_target!r}. Known IDs: {', '.join(sorted(valid_ids)) or '(none)'}", Colors.RED))
        sys.exit(2)
    if ack_advisory(ack_target):
        print(color(f"  ✓ Acknowledged advisory {ack_target}. It will no longer trigger startup banners.", Colors.GREEN))
    else:
        print(color(f"  ✗ Could not save the acknowledgement for {ack_target}. Make sure {_DHH}/config.yaml is "
                    f"writable (`hermes config path` prints the exact file), then re-run "
                    f"`hermes doctor --ack {ack_target}`.", Colors.RED))
        sys.exit(1)


def _print_summary(should_fix: bool, total: Finding) -> None:
    print()
    remaining = total.issues + total.manual_issues
    numbered = "".join(f"  {i}. {issue}\n" for i, issue in enumerate(remaining, 1))
    if should_fix and total.fixed > 0:
        print(color("─" * 60, Colors.GREEN))
        print(color(f"  Fixed {total.fixed} issue(s).", Colors.GREEN, Colors.BOLD), end="")
        print(color(f" {len(remaining)} issue(s) require manual intervention.", Colors.YELLOW, Colors.BOLD) if remaining else "")
        print()
        if remaining:
            print(numbered)
    elif remaining:
        print(color("─" * 60, Colors.YELLOW))
        print(color(f"  Found {len(remaining)} issue(s) to address:", Colors.YELLOW, Colors.BOLD))
        print()
        print(numbered)
        if not should_fix and total.issues:
            print(color("  Tip: run 'hermes doctor --fix' to auto-fix what's possible.", Colors.DIM))
    else:
        print(color("─" * 60, Colors.GREEN))
        print(color("  All checks passed! 🎉", Colors.GREEN, Colors.BOLD))
    print()


def run_doctor(args):
    """Run diagnostic checks."""
    should_fix = getattr(args, 'fix', False)
    # Doctor runs from the interactive CLI, so CLI-gated tool checks (e.g. cronjob) see the same context.
    os.environ.setdefault("HERMES_INTERACTIVE", "1")
    if getattr(args, 'ack', None):
        return _ack_advisory(args.ack)
    print()
    for line in ("┌─────────────────────────────────────────────────────────┐",
                 "│                 🩺 Hermes Doctor                        │",
                 "└─────────────────────────────────────────────────────────┘"):
        print(color(line, Colors.CYAN))
    total = Finding()
    from hermes_cli.left_core_migration import installs_held
    with installs_held():  # a diagnostic: provider checks resolve through the runtime, which would install
        for title, check in DOCTOR_CHECKS:
            if title:
                _section(title)
            total.merge(check(should_fix))
        # Opt-in live probes run AFTER all static checks (`--live`: real network calls; bounded + read-only).
        with warn_on_error(""):
            from hermes_cli.doctor_live import maybe_run_live_checks
            maybe_run_live_checks(args, total.manual_issues)
    _print_summary(should_fix, total)
    return int(bool(total.issues or total.manual_issues))
