"""`SessionReader.record_delivery`, the calling side: who may record, then the gateway that serves the profile.

The gateway owns the write. Inside it the call is direct, since asking its own control socket from the event loop
would wait on itself; a CLI, a standalone cron run or a dashboard asks over the socket.
"""

import sys
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_cli.plugins_context import PluginContext

RECORD_RULE = ("saving deliveries as sessions is accepted only from plugins bundled with Hermes or installed from "
               "the Hermes plugin catalog at tier verified or official")
_WAIT_SECONDS = 10.0
_OUTCOMES = {"saved": "The delivery was saved", "unconfirmed": "The save of the delivery is unconfirmed"}


def _own_platform(ctx: "PluginContext", wanted: str | None) -> str:
    """The platform this plugin registered, *wanted* when it registered several."""
    own = sorted({r.key for r in list(ctx._manager._registration_order)
                  if r.active and r.kind == "platform" and ctx._owns_provider("platform", r.key)})
    if wanted is not None:
        if wanted not in own:
            raise PermissionError(f"{ctx.plugin_id} did not register the platform {wanted!r}")
        return wanted
    if not own:
        raise PermissionError(f"{ctx.plugin_id} has no registered platform to save a delivery for")
    if len(own) > 1:
        raise ValueError(f"{ctx.plugin_id} registered several platforms; pass platform= as one of {', '.join(own)}")
    return own[0]


def _ask_gateway(home: Path, params: dict[str, object], data: bytes) -> dict[str, object]:
    from gateway.control_socket import query_gateway_control_checked
    from gateway.delivery_record import INLINE_TEXT_BYTES, RECORD_VERB, inline_text, record_delivery, staged_text
    from gateway.run_platform_reconcile import requested_profile
    from hermes_cli.gateway import _current_profile_name
    from hermes_cli.gateway_platform_live import serving_gateway_home

    # A process that never imported the runner's module holds no gateway; importing it to ask is slow.
    module = sys.modules.get("gateway.run")
    runner = module._gateway_runner_ref() if module is not None else None
    if runner is not None and requested_profile(runner, params)[1] is None:
        return record_delivery(runner, {**params, **inline_text(data)})
    gateway_home = serving_gateway_home(_current_profile_name() or "default", home.resolve())
    try:
        with nullcontext(inline_text(data)) if len(data) <= INLINE_TEXT_BYTES else staged_text(home, data) as text:
            answer, reached = query_gateway_control_checked(
                gateway_home, RECORD_VERB, params={**params, **text}, timeout=_WAIT_SECONDS)
    except OSError as error:
        return {"error": f"its text could not be staged for the gateway ({error.strerror or type(error).__name__})"}
    if answer is not None:
        return answer
    if not reached:
        return {"error": "no running gateway serves this profile, so nothing was saved"}
    return {"error": "the gateway was reached but did not answer; one older than this Hermes needs a restart",
            "outcome": "unconfirmed"}


def record(ctx: "PluginContext", home: Path, text: str, title: str | None, scheduled: bool,
           platform: str | None) -> dict[str, object]:
    from gateway.delivery_record import MAX_TITLE_CHARS, text_bytes
    from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error
    from hermes_sdk.services import SessionStoreError
    from .policy import owner_profile_scope

    if title is not None and not isinstance(title, str):
        raise TypeError("title must be a string or None")
    data = text_bytes(text)
    with owner_profile_scope(home):  # the install record and the gateway are the owning profile's
        if refusal := login_backend_provenance_error(ctx.manifest, rule=RECORD_RULE):
            raise PermissionError(refusal)
        params: dict[str, object] = {
            "home": str(home), "platform": _own_platform(ctx, platform),
            "title": title[:MAX_TITLE_CHARS] if title is not None else None, "scheduled": bool(scheduled),
        }
        answer = _ask_gateway(home, params, data)
    session = answer.get("session")
    if not isinstance(session, dict):
        outcome = _OUTCOMES.get(str(answer.get("outcome")), "The delivery was not saved")
        raise SessionStoreError(f"{outcome}: {answer.get('error') or 'unexpected gateway answer'}")
    return session
