"""Frontend startup checks shared by classic chat and top-level one-shot."""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger(__name__)


def ensure_launch_provider(args) -> bool:
    from hermes_cli.gateway_chat import bypass_launch
    if bypass_launch(args):
        # The owner freezes code defaults for this launch; the profile is the thing under
        # investigation, so the client must not probe or repair it either.
        return True
    from hermes_cli.main import _first_run_setup_guard, _has_any_provider_configured

    # A resumed/remote session owns its provider policy. Explicit endpoint/key
    # launches can also be usable without a configured local profile.
    if (
        getattr(args, "resume", None)
        or os.environ.get("HERMES_TUI_GATEWAY_URL", "").strip()
        or getattr(args, "base_url", None)
        or getattr(args, "api_key", None)
    ):
        return True
    from hermes_cli.free_tier_bootstrap import run_bootstrap

    run_bootstrap(announce=False)
    ready = _has_any_provider_configured()
    if not ready:
        # A provider key held only in a plugin-backed secret source (Proton Pass, 1Password,
        # …) registers at plugin discovery — which this client otherwise leaves to the
        # gateway — so the preflight would read it as unset and fall into first-run setup
        # (bypass launches returned above). Discover once here and re-check.
        from hermes_cli.main import _ensure_plugin_secret_sources

        if _ensure_plugin_secret_sources():
            ready = _has_any_provider_configured()
    if ready:
        from hermes_cli.key_only_route import adopt_and_tell
        adopt_and_tell(args)
        return True
    return _first_run_setup_guard(args)


def launch_gateway_chat(args) -> int:
    try:
        from hermes_cli.main import _confirm_startup_expensive_model_override
        from hermes_cli.gateway_chat import launch_from_args, bypass_launch

        # Consent belongs before discovery/admission, even with --yolo. A bypass launch has
        # no profile-derived model/provider to guard and must not read config.yaml here.
        if not bypass_launch(args):
            _confirm_startup_expensive_model_override(args)
        return launch_from_args(args)
    except ImportError as exc:
        from hermes_constants import emit_partial_update_hint

        if emit_partial_update_hint(exc):
            return 1
        raise


def _confirm_startup_expensive_model_override(args) -> None:
    """Guard startup -m/--provider overrides before the first API call."""
    explicit_model = (getattr(args, "model", None) or "").strip()
    explicit_provider = (getattr(args, "provider", None) or "").strip()
    if not explicit_model and not explicit_provider:
        return

    try:
        from hermes_cli.cli_typeahead import ask_startup_question
        from hermes_cli.config import load_config
        from hermes_cli.model_selection_guards import combined_message, selection_warnings
    except Exception as exc:
        logger.warning("startup model cost guard unavailable: %s", exc)
        return

    try:
        config = load_config()
    except Exception as exc:
        logger.warning("startup model cost guard could not load config: %s", exc)
        config = {}
    _dict = lambda v: v if isinstance(v, dict) else {}
    config = _dict(config)
    model_cfg = _dict(config.get("model"))
    security_cfg = _dict(config.get("security"))

    model = explicit_model or (model_cfg.get("default") or "").strip()
    if not model:
        return
    provider = (explicit_provider or model_cfg.get("provider") or "").strip()
    try:
        # Unified registry: cost guard + id-keyed guards (e.g. the
        # data-training-tier warning) all fire at startup too.
        warnings = selection_warnings(
            model,
            provider=provider,
            base_url=(model_cfg.get("base_url") or ""),
            api_key=(model_cfg.get("api_key") or ""),
        )
    except Exception as exc:
        logger.warning("startup model cost guard failed for %s/%s: %s", provider, model, exc)
        return
    if not warnings:
        return

    # Intentionally independent of --yolo / --accept-hooks: those approve local
    # command risk, not paid aggregator spend or a surprising provider route.
    is_interactive = sys.stdin.isatty()
    if not is_interactive and security_cfg.get("allow_data_training_tiers_noninteractive") is True:
        acknowledged = [w for w in warnings if w.kind == "data_policy"]
        if acknowledged:
            sys.stderr.write(combined_message(acknowledged) + "\n")
            sys.stderr.write(
                "Proceeding in non-interactive mode because "
                "security.allow_data_training_tiers_noninteractive is true.\n"
            )
            warnings = [w for w in warnings if w.kind != "data_policy"]
            if not warnings:
                return

    message = combined_message(warnings)
    if not is_interactive:
        sys.stderr.write(message + "\n")
        if any(warning.kind == "data_policy" for warning in warnings):
            sys.stderr.write(
                "To acknowledge data-training tiers for unattended runs, set "
                "security.allow_data_training_tiers_noninteractive to true "
                "in config.yaml.\n"
            )
        sys.stderr.write(
            "Refusing this startup model override in non-interactive mode. "
            "Run interactively and confirm if you intend to use it.\n"
        )
        raise SystemExit(1)

    sys.stderr.write(message + "\n")
    try:
        reply = ask_startup_question("Use this model for this invocation? [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        reply = ""
    if reply not in {"y", "yes"}:
        sys.stderr.write("Model override cancelled.\n")
        raise SystemExit(1)
