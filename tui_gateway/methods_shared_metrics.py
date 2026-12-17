"""Shared-metrics consent JSON-RPC handlers (the Desktop twin of ``hermes setup``'s Shared Metrics
section). Both opt-ins live in the focused profile's config.yaml exactly where the wizard writes
them — ``telemetry.shared_metrics.enabled`` (local collection) and ``.send`` (daily upload) — so the
CLI and the app can never disagree about the answer. ``shared_metrics.set`` enforces the wizard's
invariant (sending needs collection) and reconciles the consent windows in the local store on every
change, through the same single writer the wizard uses.
Bodies are rebound onto server.py's globals (method_ctx.bind_module) and reference them bare.
"""

import logging
from typing import TYPE_CHECKING

from .method_ctx import HandlerRegistry, bind_module

if TYPE_CHECKING:
    # Installed by bind_module against the owning server namespace, not imported at runtime.
    from collections.abc import Callable

    _ok: Callable[..., dict]
    _err: Callable[..., dict]
    _load_cfg: Callable[[], dict]
    _load_cfg_raw: Callable[[], dict]
    _save_cfg: Callable[[dict], None]
    _write_config_changes: Callable[..., None]
    _resolve_session_platform: Callable[[], str]

logger = logging.getLogger(__name__)
_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


def _shared_metrics_consent(cfg) -> dict:
    """The one ``{enabled, send, decided, reask}`` reading every surface shares (CLI offer included)."""
    from hermes_cli.observability.shared_metrics_consent import consent_state

    return consent_state(cfg)


def _shared_metrics_record_setup_completed(cfg) -> None:
    """Desktop has no setup-finish RPC; this first-run answer is the one backend call made once,
    right after onboarding settles. A no-op (inside the events API) unless collection is on."""
    from hermes_cli.observability.shared_metrics_events import record_setup_completed

    model = cfg.get("model") if isinstance(cfg, dict) else None
    provider = model.get("provider") if isinstance(model, dict) else None
    record_setup_completed(surface="desktop", provider=provider if isinstance(provider, str) and provider else None)


def _tui_model_friction(signal, session, turns=1):
    from hermes_cli.observability.shared_metrics_model import record_model_friction
    record_model_friction(
        signal, session_id=session.get("session_key"), agent=session.get("agent"),
        hermes_home=session.get("profile_home"), turns=turns)


@method("shared_metrics.status")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """``{enabled, send, decided, reask}`` for the focused profile. A pure read of config.yaml (no defaults
    merged, so ``decided`` sees only what the user wrote)."""
    try:
        return _ok(rid, _shared_metrics_consent(_load_cfg()))
    except Exception as e:
        return _err(rid, 5095, str(e))


@method("shared_metrics.set")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Write both opt-ins at once and reconcile the consent windows. ``send`` is forced off when
    ``enabled`` is off (the wizard's rule: sending cannot outlive collection, and turning collection
    off withdraws send consent). ``first_run`` marks the Desktop first-run answer, which also records
    the setup-completed metric. Answers the stored ``{enabled, send, decided, reask}``."""
    enabled = params.get("enabled") is True
    send = enabled and params.get("send") is True
    from hermes_cli.config_backend import ConfigWriteError, supports_file_tooling
    from hermes_cli.observability.shared_metrics_consent import OFFER_VERSION, set_answer
    try:
        if supports_file_tooling():
            cfg = _load_cfg_raw()
            set_answer(cfg, enabled, send)
            _save_cfg(cfg)
        else:
            # Explicit keys: refused as a whole when locked, never saved-minus-the-locked-part
            # while the consent bookkeeping below records the proposed answer.
            _write_config_changes({"telemetry.shared_metrics.enabled": enabled,
                                   "telemetry.shared_metrics.send": send,
                                   "telemetry.shared_metrics.offer_version": OFFER_VERSION})
            cfg = _load_cfg_raw()
    except ConfigWriteError as e:
        return _err(rid, 4002, str(e))
    except Exception as e:
        return _err(rid, 5096, str(e))
    from hermes_cli.setup import _record_send_consent_change
    # Unconditional, like the wizard: a send key already false may still have an open window.
    _record_send_consent_change(enabled=send)
    if not enabled:
        from hermes_cli.observability.shared_metrics_desktop import purge_onboarding_latches
        from hermes_cli.observability.shared_metrics_process import purge_pending_receipts
        from hermes_constants import get_hermes_home

        purge_onboarding_latches()
        purge_pending_receipts(get_hermes_home())
    if params.get("first_run") is True:
        _shared_metrics_record_setup_completed(cfg)
    return _ok(rid, _shared_metrics_consent(cfg))


@method("privacy.data_use")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """``{routes}``: what each configured route's vendor documents about training on and retaining
    prompts, beside (and independent of) the usage-stats answer above. A pure read of config.yaml."""
    from hermes_cli.model_data_policy_guard import configured_routes_data_use

    try:
        return _ok(rid, {"routes": configured_routes_data_use(_load_cfg())})
    except Exception as e:  # an unreadable config.yaml answers an error, never a guessed policy
        logger.exception("privacy.data_use failed")
        return _err(rid, 5099, str(e))


@method("shared_metrics.slash_command")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """The Desktop and Ink TUI dispatchers call this once per user-typed slash command, locally
    handled ones included; the gateway never counts slash.exec / command.dispatch itself, so
    each command lands exactly once. Always ``{ok: true}`` (the events API never raises)."""
    from hermes_cli.observability.shared_metrics_events import record_slash_command

    record_slash_command(command=str(params.get("command") or ""), surface=_resolve_session_platform())
    return _ok(rid, {"ok": True})


@method("shared_metrics.startup_latency")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """The Ink TUI (gateway ready) and Desktop (backend attached) each report their own launch ->
    ready time once per launch; ``launch_id`` latches it here too, so a reconnect to this backend
    never re-counts. A Desktop on a URL/cloud backend has no ``HERMES_DESKTOP`` here, so the
    client's declared surface wins over env detection. Always ``{ok: true}``."""
    from hermes_cli.observability.shared_metrics_startup import record_rpc_startup_latency

    record_rpc_startup_latency(
        client_surface=params.get("surface") or _resolve_session_platform(), elapsed_ms=params.get("elapsed_ms"),
        launch_id=params.get("launch_id"),
    )
    return _ok(rid, {"ok": True})


# ---- v4 reliability ----
@method("shared_metrics.update_run")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Desktop reports each packaged self-update once (a pending record survives the restart that
    applies it and is sent on the next backend attach). Always ``{ok: true}``."""
    from hermes_cli.observability.shared_metrics_update import record_desktop_update

    record_desktop_update(
        outcome=params.get("outcome"), failed_stage=params.get("failed_stage"),
        duration_ms=params.get("duration_ms"), mechanism=params.get("mechanism"),
        from_commit_date=params.get("from_commit_date"),
    )
    return _ok(rid, {"ok": True})
# ---- end v4 reliability ----


# ---- v5 desktop ----
@method("shared_metrics.desktop_feature_use")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Desktop reports each area the user opened, at most once per UTC day (latched on both sides).
    Always ``{ok: true}``; a no-op unless shared metrics are on."""
    from hermes_cli.observability.shared_metrics_desktop import record_desktop_feature_use

    record_desktop_feature_use(area=params.get("area"))
    return _ok(rid, {"ok": True})


@method("shared_metrics.desktop_friction")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """One Desktop friction event (dismissed notice, error toast by category, renderer crash, backend
    disconnect, slow frame), capped per day. Always ``{ok: true}``."""
    from hermes_cli.observability.shared_metrics_desktop import record_desktop_friction

    record_desktop_friction(kind=params.get("kind"), detail=params.get("detail"))
    return _ok(rid, {"ok": True})


@method("shared_metrics.desktop_onboarding")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """One Desktop first-run step transition, once per (step, event) per profile. ``recorded: true``
    once settled (row and claim committed together, or already claimed) so the client stops resending;
    false keeps it pending. ``ok`` stays for older clients, which ack on any reply."""
    from hermes_cli.observability.shared_metrics_desktop import record_desktop_onboarding

    recorded = record_desktop_onboarding(step=params.get("step"), event=params.get("event"))
    return _ok(rid, {"ok": True, "recorded": recorded})


@method("shared_metrics.desktop_dislike")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """One Desktop dislike signal (quick close, cancelled flow, setting changed vs default, rage click,
    undo, feature disabled), capped per signal per day. For a setting the backend reads the saved value
    and compares it to the default itself; only the key and the direction are recorded."""
    from hermes_cli.observability.shared_metrics_desktop import record_desktop_dislike

    record_desktop_dislike(signal=params.get("signal"), target=params.get("target"), setting=params.get("setting"))
    return _ok(rid, {"ok": True})


@method("shared_metrics.desktop_daily")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """One finished Desktop day: mode use (Bot Mode vs Sessions, with the bot count) and button presses
    per action. ``{recorded: true}`` once settled, so the client drops the day; false keeps it."""
    from hermes_cli.observability.shared_metrics_desktop import record_desktop_daily

    recorded = record_desktop_daily(
        day=params.get("day"), modes=params.get("modes"), actions=params.get("actions"),
        bot_count=params.get("bot_count"),
    )
    return _ok(rid, {"recorded": recorded})


@method("shared_metrics.desktop_long_frames")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """One finished Desktop day's long-frame histogram with its visible time; ``{recorded}`` as for
    ``desktop_daily``."""
    from hermes_cli.observability.shared_metrics_desktop import record_desktop_long_frames

    recorded = record_desktop_long_frames(
        day=params.get("day"), frames=params.get("frames"), visible_ms=params.get("visible_ms"),
        desktop_os=params.get("desktop_os"))
    return _ok(rid, {"recorded": recorded})


@method("shared_metrics.desktop_connections")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """One finished Desktop day of saved machine connections (counts by type) and connect outcomes;
    ``{recorded}`` as for ``desktop_daily``."""
    from hermes_cli.observability.shared_metrics_desktop import record_desktop_connections

    recorded = record_desktop_connections(
        day=params.get("day"), inventory=params.get("inventory"), used_kinds=params.get("used_kinds"),
        used_count=params.get("used_count"), switches=params.get("switches"))
    return _ok(rid, {"recorded": recorded})
# ---- end v5 desktop ----


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
