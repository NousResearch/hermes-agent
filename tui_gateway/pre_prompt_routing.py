"""Pre-input session routing helpers for ``prompt.submit``."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
import logging
from typing import Any

_INTERNAL_HOSTED_PARAMS = ("_hosted_task", "_hosted_terminal_callback", "_hosted_images", "_turn_author")


@dataclass(frozen=True)
class PrePromptRoutingHost:
    """Bound ``tui_gateway.server`` state passed in by ``methods_prompt``."""

    sessions: dict[str, dict]
    methods: dict[str, Callable[..., Any]]
    create_session: Callable[..., dict]
    client_surfaces: Collection[str]
    truncation_params: tuple[str, ...]
    logger: logging.Logger


def with_routed_session_id(response: dict, routed_session_id: str | None) -> dict:
    """Attach ``routed_session_id`` to a successful ``prompt.submit`` result."""
    if (
        routed_session_id
        and isinstance(response, dict)
        and "result" in response
        and isinstance(response["result"], dict)
        and "error" not in response
    ):
        response["result"]["routed_session_id"] = routed_session_id
    return response


def _should_run_pre_prompt_submit_hook(
    params: dict, text: object, display_kind: str | None, truncation_params: tuple[str, ...]
) -> bool:
    if display_kind == "hidden" or not isinstance(text, str) or not text.strip():
        return False
    if params.get("queued"):
        return False
    if any(params.get(k) is not None for k in truncation_params):
        return False
    return not any(params.get(k) is not None for k in _INTERNAL_HOSTED_PARAMS)


def _resolve_pre_prompt_profile(params: dict, current_session: object) -> str | None:
    raw_profile = params.get("profile")
    if isinstance(raw_profile, str) and raw_profile.strip():
        return raw_profile.strip()
    if isinstance(current_session, dict):
        sess_profile = current_session.get("profile_name")
        if isinstance(sess_profile, str) and sess_profile.strip():
            return sess_profile.strip()
    return None


def _route_new_session(
    rid: Any, params: dict, sid: str, result: dict, host: PrePromptRoutingHost
) -> tuple[str, dict, str | None]:
    current_session = host.sessions.get(sid)
    profile = _resolve_pre_prompt_profile(params, current_session)
    create_params: dict = {}
    if profile:
        create_params["profile"] = profile
    if isinstance(current_session, dict):
        for key in ("cwd", "source"):
            if current_session.get(key):
                create_params[key] = current_session[key]
    raw_title = result.get("title")
    if isinstance(raw_title, str) and raw_title.strip():
        create_params["title"] = raw_title.strip()
    try:
        created = host.create_session(rid, create_params)
    except Exception:
        host.logger.warning("pre_prompt_submit new_session creation failed", exc_info=True)
        return sid, params, None
    created_res = created.get("result") if isinstance(created, dict) and "error" not in created else None
    new_sid = created_res.get("session_id") if isinstance(created_res, dict) else None
    if isinstance(new_sid, str) and new_sid.strip():
        resolved = new_sid.strip()
        return resolved, {**params, "session_id": resolved}, resolved
    host.logger.warning("pre_prompt_submit new_session returned no session_id: %r", created)
    return sid, params, None


def _route_existing_session(
    rid: Any, params: dict, sid: str, target_sid: str, host: PrePromptRoutingHost
) -> tuple[str, dict, str | None]:
    if target_sid == sid:
        return sid, params, None
    if target_sid in host.sessions:
        return target_sid, {**params, "session_id": target_sid}, target_sid

    resume_handler = host.methods.get("session.resume")
    if callable(resume_handler):
        profile = _resolve_pre_prompt_profile(params, host.sessions.get(sid))
        resume_params: dict = {"session_id": target_sid}
        if profile:
            resume_params["profile"] = profile
        try:
            resumed = resume_handler(rid, resume_params)
        except Exception:
            host.logger.warning("pre_prompt_submit resume for %s failed", target_sid, exc_info=True)
            return sid, params, None
        resumed_res = resumed.get("result") if isinstance(resumed, dict) and "error" not in resumed else None
        resolved_sid = resumed_res.get("session_id") if isinstance(resumed_res, dict) else None
        if isinstance(resolved_sid, str) and resolved_sid.strip() in host.sessions:
            resolved = resolved_sid.strip()
            return resolved, {**params, "session_id": resolved}, resolved
        if target_sid in host.sessions:
            return target_sid, {**params, "session_id": target_sid}, target_sid

    host.logger.warning("pre_prompt_submit route target session %s unavailable; failing open", target_sid)
    return sid, params, None


def apply_pre_prompt_submit_hook(
    rid: Any, params: dict, sid: str, text: object, display_kind: str | None, *, host: PrePromptRoutingHost
) -> tuple[str, dict, str | None]:
    """Run ``pre_prompt_submit`` before session lookup/append; return ``(sid, params, routed_sid)``.

    Skipped for hidden, empty/non-string, queued, rewind, and internal hosted/relay submits.
    Fail-open on plugin errors or missing/unresumable target sessions.
    """
    if not _should_run_pre_prompt_submit_hook(params, text, display_kind, host.truncation_params):
        return sid, params, None

    try:
        from hermes_cli.lifecycle import has_hook, invoke_hook  # health: allow PLC0415 -- avoid circular import between tui_gateway and hermes_cli at module load
    except (ImportError, AttributeError):
        return sid, params, None

    if not has_hook("pre_prompt_submit"):
        return sid, params, None

    surface = params.get("surface") if params.get("surface") in host.client_surfaces else ""
    profile = _resolve_pre_prompt_profile(params, host.sessions.get(sid))

    try:
        hook_results = invoke_hook(
            "pre_prompt_submit",
            session_id=sid,
            text=text,
            surface=surface,
            profile=profile,
        )
    except Exception:  # fail-open: a plugin hook must never block prompt submission
        host.logger.warning("pre_prompt_submit invocation failed", exc_info=True)
        return sid, params, None

    for result in hook_results:
        if not isinstance(result, dict):
            continue
        action = result.get("action")
        if action == "allow":
            return sid, params, None
        if action != "route":
            continue
        if result.get("new_session") is True:
            return _route_new_session(rid, params, sid, result, host)

        raw_target = result.get("session_id")
        if not isinstance(raw_target, str) or not raw_target.strip():
            host.logger.debug("pre_prompt_submit route ignored: invalid session_id=%r", raw_target)
            continue
        return _route_existing_session(rid, params, sid, raw_target.strip(), host)

    return sid, params, None
