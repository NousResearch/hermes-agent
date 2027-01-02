"""Per-turn callback runner (progress/status/voice/run_sync) for the gateway agent turn.

``TurnRunner`` owns the per-turn callbacks ``GatewayRunner._run_agent_inner`` binds. ``gateway.run``
internals are imported lazily inside method bodies (import cycle), so ``patch("gateway.run.X")``
keeps intercepting them at call time.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import queue
import re
import threading
import time
from contextlib import suppress
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from agent.i18n import t
from agent.interrupt_compat import _accepts_keyword
from agent.compaction.assembly import canonicalize_replay_history
from agent.stream_diag import turn_trace_begin, turn_trace_mark, turn_trace_span
from agent.turn_facade_lease import STOPPED_BEFORE_START, STOPPED_BEFORE_START_EXIT
from agent.turn_failure_copy import classify_turn_outcome
from gateway.bot_peer_notices import reply_for_author
from gateway.config import Platform
from gateway.media_repair import repair_explicit_computer_use_media_paths
from gateway.platforms.base import _AUDIO_EXTS, BasePlatformAdapter
from gateway.platforms.base_exec_approval import (
    approval_kind_scope, card_reason_with_why, ea_default_reason_text, with_approval_kind)
from gateway.run_resume_evidence import ResumeEvidence, resume_evidence_history
from gateway.session_results import settled_outcome
from gateway.turn_context import TurnAbandoned, TurnContext, turn_abandoned
from hermes_cli.config import cfg_get
from hermes_cli.mem_trim import note_agent_building
from hermes_cli.plugins_dispatch import stream_held
from session_rules.display_kinds import PRODUCER_NOTICE_DISPLAY_KINDS
from session_rules.recovery import trailing_tool_run_has_receipt
from terminal_backends.terminal_scope import bind_terminal_task
from utils import is_truthy_value

if TYPE_CHECKING:  # string annotations only; never imported at runtime (cycle)
    from gateway.run import GatewayRunner

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


def streams_reply_text(adapter: Any) -> bool:
    """Whether a reply may be shown on ``adapter`` while it is written. A platform that can neither edit a sent
    message nor stream natively would keep the first piece forever and then get the whole answer again."""
    return bool(getattr(adapter, "SUPPORTS_MESSAGE_EDITING", True) or getattr(adapter, "SUPPORTS_NATIVE_STREAMING", False))


async def run_turn_stream_consumer(stream_consumer_holder: list, task_id: str | None) -> None:
    """Wait up to 10s for run_sync's consumer; bind the task ID in the stream's separate context."""
    for _ in range(200):
        if (consumer := stream_consumer_holder[0]) is not None:
            with bind_terminal_task(task_id):
                await consumer.run()
            return
        await asyncio.sleep(0.05)


# Consecutive turns a session's persisted transcript may lag its live cached history before
# _load_turn_history escalates the lag line from WARNING to ERROR (#114266: 11 days of WARNING).
_TRANSCRIPT_LAG_ESCALATION_TURNS = 3

# Exact refusals retained for older adapters/connectors without destination preflight.
# Substring matching would also silence transient thread-resolution errors.
_CARD_DESTINATION_REFUSALS = {
    "No Slack thread target",
    "slack task_card requires a thread anchor",
    "slack task_card requires a thread anchor (Slack streams are thread replies)",
}


def _settled_result(fut, outcome: str):
    """The send's result for the receipt log; None when it never resolved or raised."""
    if outcome == "ambiguous":
        return None
    try:
        return fut.result(timeout=0)
    except Exception:  # health: allow BLE001 -- already classified and logged by _approval_send_outcome
        return None


def _renders_exec_approval_buttons(adapter_cls: type) -> bool:
    """True when the adapter class renders native approval buttons. BasePlatformAdapter subclasses
    say so through ``supports_exec_approval_buttons``; anything else (test doubles, relay-style
    duck types) counts when it defines ``send_exec_approval`` itself."""
    probe = getattr(adapter_cls, "supports_exec_approval_buttons", None)
    if callable(probe) and issubclass(adapter_cls, BasePlatformAdapter):
        return bool(probe())
    return getattr(adapter_cls, "send_exec_approval", None) is not None


# Rendered on a native clarify card whose wait ended without a click (mirrors the notice the
# Slack click handler shows on a dead entry).
def _clarify_expired_notice() -> str:
    return t("gateway.clarify.expired")


# run_conversation result keys the gateway projection carries verbatim so a finite viewer's
# `-z --usage-file` ledger (hermes_cli/oneshot._USAGE_KEYS) reads what the in-process path did.
_LEDGER_PASSTHROUGH_KEYS = (
    "estimated_cost_usd", "cost_status", "cost_source", "cache_read_tokens", "cache_write_tokens",
    "reasoning_tokens", "total_tokens", "provider", "turn_exit_reason", "service_tier", "output_capped",
)
# Beside ``failure_reason`` and ``error``: what ``agent.error_surface.build_error_surface_from_result`` reads,
# so the authority's ``message.complete`` carries the same error card the TUI path builds;
# ``usage_window_message`` also marks a window-plan refusal for the chat rewording.
_FAILURE_DESCRIPTOR_KEYS = (
    "auth_kind", "free_tier", "free_plan_limit", "failure_retryable", "failure_resets_at",
    "usage_window_message", "primary_auth_failure", "tools_may_have_run")


def _finite_viewer_turn() -> bool:
    from gateway.session_finite import finite_turn_required
    return finite_turn_required() is True


def _compression_count(agent) -> int | None:
    """The agent's engine compaction count (``engine_outcome``); ``None`` without a context engine."""
    from agent.compaction.host_views import agent_engine
    from agent.compaction.ui.display import engine_outcome
    return engine_outcome(agent_engine(agent)).compression_count


_RECEIPT_STATUS = {"interrupted": "interrupted", "failed": "error", "completed": "complete"}


def _persisted_turn(agent, agent_history, result, compressions) -> dict | None:
    """``message.complete.persisted_turn`` for this turn, the receipt the TUI gateway's own turns
    publish: clients bind the streamed reply to its stored row instead of comparing words. The
    agent copies ``conversation_history`` into its message list, so an untouched pre-turn prefix
    is the same dicts (transcript rows here carry no ``_row_id`` to compare)."""
    from agent.persisted_turn_receipt import persisted_turn_receipt
    if not isinstance(result, dict):
        return None
    return persisted_turn_receipt(
        result.get("messages"), getattr(agent, "_persist_user_message_idx", None), agent_history,
        result.get("final_response"), _RECEIPT_STATUS[settled_outcome(result)],
        compression_unchanged=type(compressions) is int and compressions == _compression_count(agent),
        prefix_row_matches=lambda before, after: before is after,
        turn_uids=getattr(agent, "_current_turn_uids", ()))


def _agent_persisted_flag(result, agent) -> bool:
    """Whether the runtime that ran this turn already wrote its rows to SQLite. An explicit
    ``agent_persisted`` in *result* (codex app-server) wins; otherwise the agent must actually
    hold the session DB handle the gateway injected at turn START. Defaulting to the runner's
    CURRENT ``_session_db`` instead let a handle that recovered mid-turn (retry-backoff window
    closing, a pinned handle re-resolved) claim a turn that was built with none: the agent's
    flush no-ops without a handle, the gateway then skips its own transcript write, and the
    turn never reaches state.db while sessions.json keeps touching (#140823)."""
    explicit = result.get("agent_persisted")
    if explicit is not None:
        return bool(explicit)
    if agent is None or getattr(agent, "_session_db", None) is None:
        return False
    # A DB handle is not evidence of a successful flush: on a persistence failure the gateway owns the
    # retryable user row only when the agent never wrote it. The turn-start flush stamps the row it wrote
    # (``_db_persisted``), and a later tool-round failure must not get a second copy of that row.
    if str(result.get("failure_reason") or "").startswith("session_persistence_failed:"):
        from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
        idx, messages = getattr(agent, "_persist_user_message_idx", None), result.get("messages") or []
        user_row = messages[idx] if isinstance(idx, int) and 0 <= idx < len(messages) else None
        return isinstance(user_row, dict) and bool(user_row.get(_DB_PERSISTED_MARKER))
    return True


class _NoStreamConsumer(RuntimeError):
    """Raised by the delta callback when nothing consumed the text; ``_call_quietly`` turns it into
    'not delivered' so the agent's partial-delivery accounting matches what the user saw."""


class _ExecApprovalDeclined(RuntimeError):
    """The connector refused the approval card's destination.

    Raised (not returned) so it propagates out of `_approval_notify_sync` to
    `_await_gateway_decision`, whose notify-failure path drops the central
    approval queue entry and unblocks the waiting tool. A plain return
    suppressed the text fallback but left that entry pending.
    """


from gateway.run_turn_progress import GatewayTurnProgressMixin
from gateway.session_execution import GatewaySessionAgentMixin, ready_to_build_agent


def _settle_api_runtime_lock(agent, result, captured):
    """Main's ``_finish_turn_result`` for an API admission: a request that named a model or
    route records the served runtime on the usage (the OpenAI-compatible doors report it as the
    response ``model``, #118254), and a confirmed model lock settles only on the runtime it
    named — a mismatch fails the turn."""
    from gateway.session_api_turn import api_execution
    api = api_execution.get()
    if api is None or not isinstance(result, dict):
        return
    settings = api['settings']
    locked = bool(settings.get('confirmed_runtime_lock'))
    route_source = settings.get('route_source') or ''
    if not (locked or settings.get('route') or settings.get('requested_runtime')
            or route_source not in ('', 'global')):
        return
    try:
        captured['usage']['runtime'] = api['adapter']._turn_runtime_metadata(
            agent, route=settings.get('route'), requested_runtime=settings.get('requested_runtime'),
            route_source=route_source, confirmed_runtime_lock=locked,
            resolved_runtime=api.get('resolved_runtime'))
    except RuntimeError as exc:
        result.update(final_response='', failed=True, completed=False, error=str(exc))


def _cause_chain(exc: BaseException):
    """``exc`` and every ``__cause__``/``__context__`` link below it, each once."""
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        yield link
        link = link.__cause__ or link.__context__


def _resolution_failure_identity(exc: Exception, policy, runner) -> dict[str, Any]:
    """Best-effort ``{"provider", "model"}`` for a pre-agent resolution failure so ``error_surface``
    can classify OAuth vs API-key recovery instead of defaulting to "Update API key"."""
    from hermes_cli.auth import AuthError

    waiting = getattr(exc, "waiting_model", None)
    if waiting is not None:
        # Named with the model the chat still has, clients read the failure as one of a route already left.
        from hermes_cli.providers import LLAMACPP_PROVIDER_ID
        return {"held_for_local": True, "provider": LLAMACPP_PROVIDER_ID, **({"model": waiting} if waiting else {})}
    auth_links = [link for link in _cause_chain(exc) if isinstance(link, AuthError)]
    if any(link.code == "no_provider_configured" for link in auth_links):
        return {"provider_missing": True}
    if any(link.code == "invalid_provider" for link in auth_links):
        return {}
    auth_provider = next(
        (p for link in auth_links if (p := str(link.provider or "").strip().lower()) not in ("", "auto")), "")
    policy_provider = ""
    policy_model = ""
    if policy is not None:
        with suppress(Exception):
            from gateway.session_authorities import active_authority
            frozen, model = policy.effective(active_authority(runner))
            model_cfg = frozen.get("model") if isinstance(frozen, dict) else None
            if isinstance(model_cfg, dict):
                policy_provider = str(model_cfg.get("provider") or "").strip().lower()
                policy_model = str(model or model_cfg.get("default") or "").strip()
            elif model:
                policy_model = str(model).strip()
    provider = auth_provider or ("" if policy_provider == "auto" else policy_provider)
    return {k: v for k, v in (("provider", provider), ("model", policy_model)) if v}


def _resolution_failure_reply(exc: Exception, platform: Platform) -> tuple[str, str, bool]:
    """``(chat text, failure_reason, retryable)`` for a model/credential resolution failure before the turn."""
    from agent.error_classifier import FailoverReason
    from hermes_cli.auth import AuthError, is_rate_limited_auth_error
    from hermes_cli.auth_constants import CLAUDE_CODE_REFRESH_BLOCKED, CLAUDE_CODE_RENEWAL_MESSAGE, CLI_LOGIN_REFUSAL_CODES
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError
    from persistence.core.errors import AuthorityRefusal
    auth_permanent = FailoverReason.auth_permanent.value
    if isinstance(exc, LocalRuntimeUnavailableError):
        # The chosen model is configured; its local server is down. Not a credential verdict, so
        # the client must not offer "Update API key" or sign-in: the sentence names the fix.
        return f"⚠️ {exc}", exc.error_code, exc.retryable
    if any(isinstance(link, AuthError) and link.code == CLAUDE_CODE_REFRESH_BLOCKED for link in _cause_chain(exc)):
        return f"⚠️ {CLAUDE_CODE_RENEWAL_MESSAGE}", CLAUDE_CODE_REFRESH_BLOCKED, False
    if any(isinstance(link, AuthError) and link.code == "invalid_provider" for link in _cause_chain(exc)):
        # The chat names a provider that is no longer registered (a renamed or removed custom
        # provider kept in a session pin): pick another model, no key or sign-in can fix it (#151085).
        # Checked down the chain: the gateway's channel resolver wraps it in a RuntimeError.
        return f"⚠️ {exc}", "invalid_provider", False
    no_provider = next((link for link in _cause_chain(exc)
                        if isinstance(link, AuthError) and link.code == "no_provider_configured"), None)
    if no_provider is not None:
        # Nothing is selected, so the generic "use /login" reply misleads a named profile whose login
        # is shared but whose provider choice is its own: the resolver's sentence names the fix (#88609).
        return f"⚠️ {no_provider}", auth_permanent, False
    own_login = next((link for link in _cause_chain(exc)
                      if isinstance(link, AuthError) and link.code in CLI_LOGIN_REFUSAL_CODES), None)
    if own_login is not None:
        # The provider's CLI isn't installed where the gateway runs (or a pinned path points nowhere), or every
        # pooled login is signed out: "/login" fixes neither, and the resolver's sentence names the install or
        # sign-in step.
        return f"⚠️ {own_login}", auth_permanent, False
    if isinstance(exc, AuthorityRefusal) and exc.reason == 'launch_credentials_unavailable':
        # The session's launch key is gone (a restart revoked a CLI --api-key, a route key changed):
        # the shared refusal copy names /new, never a resend.
        from agent.turn_failure_copy import launch_credentials_copy
        return launch_credentials_copy(exc), 'launch_credentials_unavailable', False
    if isinstance(exc, AuthorityRefusal):
        # Session-policy refusals carry a stable reason code (e.g. a CLI launch key revoked by
        # daemon restart): keep it in the reply so clients can act on it, and do not suggest
        # /login — the profile's own credentials were never in play.
        return (f"⚠️ This session's launch credentials are no longer available ({exc.reason}), so this "
                "message wasn't processed. Start a new session from the CLI to bind them again.", auth_permanent, False)
    if any(is_rate_limited_auth_error(link) for link in _cause_chain(exc)):
        # Quota cap with valid credentials: /login cannot help; name the reset window (#89401).
        from gateway.run import _gateway_provider_error_reply
        return _gateway_provider_error_reply(str(exc)), FailoverReason.rate_limit.value, True
    transient_auth = next(
        (link for link in _cause_chain(exc)
         if isinstance(link, AuthError) and not link.relogin_required
         and (link.code == "temporarily_unavailable" or link.retryable is True)),
        None,
    )
    if transient_auth is not None:
        raw_code = transient_auth.code or ""
        code = "overloaded" if raw_code in ("", "temporarily_unavailable", "upstream_blocked") else raw_code
        if platform == Platform.LOCAL:
            return f"⚠️ {exc}", code, True
        from gateway.run import _gateway_provider_error_reply
        return _gateway_provider_error_reply(str(exc)), code, True
    if platform == Platform.LOCAL:
        # The local operator reads the terminal: the resolver's own sentence ("provider 'custom'
        # resolved without credentials ...") is the diagnosis; /login is not. A missing or dead
        # sign-in also carries the command that restores it (``format_auth_error``), which the
        # bare sentence ("Hermes is not logged into Nous Portal.") leaves out.
        relogin = next((link for link in _cause_chain(exc)
                        if isinstance(link, AuthError) and link.relogin_required), None)
        if relogin is not None:
            from hermes_cli.auth import format_auth_error
            return f"⚠️ {format_auth_error(relogin)}", auth_permanent, False
        return f"⚠️ {exc}", auth_permanent, False
    links = list(_cause_chain(exc))
    host = any(isinstance(link, OSError) for link in links)
    auth = any(isinstance(link, AuthError) for link in links)
    if host and not auth:
        # A host-side failure (a CA bundle deleted under a long-lived process, an unreadable file)
        # with no credential verdict: /login cannot fix it, the gateway log can (#140344).
        # host_error sits on the gateway layer, so clients don't offer "Switch provider"; not retryable,
        # since a deleted bundle or unreadable store fails the same way until the host is fixed.
        return t("gateway.errors.generic_failed"), "host_error", False
    return t("gateway.errors.no_credentials"), auth_permanent, False



def _reply_context_model_message(run_message, reply_to, persist_user_message=None):
    """``(model input, persisted user message)`` for a Desktop quote-reply turn.

    The quoted excerpt is folded into the text sent to the model only; the persisted user row
    keeps the clean message (or unmodified multimodal parts), so the note never lands in the
    transcript or the streamed history."""
    from agent.reply_quote import reply_context_note, with_reply_context
    if not reply_context_note(reply_to):
        return run_message, persist_user_message
    # A native-image model input is a content-parts list. Its persisted twin must be a LIST too:
    # ``_override_replaces_content`` refuses a str override for list content, which would persist the
    # framed note. Build the clean parts before prepending, with an authored text override replacing
    # the leading text part when one was supplied.
    if isinstance(run_message, list) and not isinstance(persist_user_message, list):
        clean = [{**part} for part in run_message]
        if isinstance(persist_user_message, str) and clean and clean[0].get("type") == "text":
            clean[0]["text"] = persist_user_message
        persist_user_message = clean
    elif persist_user_message is None:
        persist_user_message = run_message
    return with_reply_context(run_message, reply_to), persist_user_message


def _observed_turn_persist_message(run_message, override, live_text):
    """The durable user row for an observed-group turn: the clean text, or for a native image turn the
    pre-wrap content-part list (a str override cannot replace list content, so the wrapped list would be
    persisted and re-wrapped every turn). A clean override still swaps the live text's leading copy."""
    if not isinstance(run_message, list):
        return override if override is not None else live_text
    first = run_message[0] if run_message else None
    if (isinstance(override, str) and isinstance(first, dict) and first.get("type") == "text"
            and isinstance(live_text, str) and str(first.get("text", "")).startswith(live_text)):
        return [{**first, "text": override + first["text"][len(live_text):]}, *run_message[1:]]
    return run_message

def _apply_claude_code_refusal_if_applicable(result: object, agent: object, refused: bool) -> None:
    """Rewrite an Anthropic auth failure when a Keychain size refusal blocked refresh during this turn."""
    if not (refused and isinstance(result, dict) and result.get("failed")):
        return
    if result.get("failure_reason") not in ("auth", "auth_permanent"):
        return
    active_provider = str(getattr(agent, "provider", "") or result.get("provider") or "").strip().lower()
    if active_provider != "anthropic":
        return
    from hermes_cli.auth_constants import CLAUDE_CODE_REFRESH_BLOCKED
    result["failure_reason"] = CLAUDE_CODE_REFRESH_BLOCKED
    result["failure_retryable"] = False


class TurnRunner(GatewayTurnProgressMixin, GatewaySessionAgentMixin):
    """Per-turn collaborator carrying ``GatewayRunner._run_agent_inner``'s tool-progress callbacks."""

    # ``None`` is a legitimate state: a turn with no owning session authority (messaging
    # adapters without a canonical session) publishes no execution events and takes no
    # controls snapshot. Class-level so every publish/snapshot seam can read it unconditionally.
    _approval_owner = None

    # Live history before replay cleanup, for the restart-resume note; None = read the transcript instead.
    _live_resume_history: list[dict] | None = None

    # This turn's must-deliver notes, as staged while it was prepared.
    _turn_notes: list[str] | tuple = ()

    def __init__(self, runner: GatewayRunner, ctx: TurnContext) -> None:
        note_agent_building()  # the agent's callbacks will close a cycle through this turn and *ctx*
        self._runner = runner
        self._ctx = ctx
        from gateway.session_authorities import active_authority
        authority = active_authority(runner)
        if authority is not None:
            source = getattr(ctx, 'source', None)
            owner_id = (source.chat_id if getattr(source, 'platform', None) == Platform.LOCAL
                        else authority.logical_owner(ctx.session_id))
            if owner_id in authority.sessions:
                from gateway.session_persistence import authority_persistence
                from persistence.core.errors import StoreUnavailable
                if (store := authority_persistence(authority)) is None:
                    raise StoreUnavailable(f"no storage handle for {authority.profile_id}")
                # A live session without its row fails the turn with the error reading the absent row raises.
                if (row := store.sessions.get(owner_id)) is None:
                    raise TypeError("'NoneType' object is not subscriptable")
                generation = row.runtime_generation
                self._approval_owner = (authority, owner_id, generation)
                if getattr(ctx, 'persist_user_display_kind', None) in PRODUCER_NOTICE_DISPLAY_KINDS:
                    # A producer notice reuses the wire id its claim's ``message.start`` carried, so the
                    # persisted user row and the replayed start share one identity (hydrate-then-replay
                    # paints one card). The claim stamped it before this turn's context was built.
                    ctx.wire_turn_id = authority.executing_wire_turn_id(owner_id, generation)


    def _publish_execution(self, event_type, payload):
        if self._approval_owner is not None:
            authority, session_id, generation = self._approval_owner
            # ``publish_execution`` stamps the turn's wire identity on reply frames (#144609).
            return authority.publish_execution(session_id, generation, event_type, payload)
        return False

    def _publish_api_tool(self, event_type, call_id, tool_name, args, result=None):
        """The retained tool payload reaches the API observers of this exact admission only;
        the shared viewer stream keeps its ID-correlated frames."""
        if self._approval_owner is not None:
            from gateway.session_api_turn import publish_api_tool_event
            authority, session_id, generation = self._approval_owner
            publish_api_tool_event(authority, session_id, generation, event_type,
                                   str(call_id or ""), str(tool_name or "tool"), args, result)

    @staticmethod
    def _adapter_has_admin_identity_gate(adapter) -> bool:
        """Whether the adapter's click callbacks enforce the delegated admin's identity.

        Delegation buttons are only safe when the click callback validates the exact
        configured admin (separation of duties). ``send_exec_approval`` is a base
        template method that always accepts ``admin_user_id`` and hands it to the
        render hook in an ``ExecApprovalPrompt``, so a signature probe can no longer
        tell the enforcing renderers from the ones that ignore the field — adapters
        that DO enforce it declare ``_enforces_delegation_admin_identity = True``.
        Everything else (including test doubles and duck-typed adapters) falls back
        to the typed ``/approve`` path, which always runs ``is_admin_user``.
        Detection failures are fail-closed: no gate.
        """
        try:
            cls = adapter if isinstance(adapter, type) else type(adapter)
            probe = getattr(cls, "supports_delegation_admin_gate", None)
            if callable(probe):
                return bool(probe())
            return bool(getattr(cls, "_enforces_delegation_admin_identity", False))
        except (TypeError, ValueError, AttributeError):
            return False

    # ── stream consumer / interim commentary wiring ─────────────────────────────────────────

    def _setup_stream_consumer(self, platform_key):
        ctx = self._ctx
        # A voice-only Grok Voice hand-off: its text must never reach the bound channel, not even
        # as a streamed draft or commentary (the final send alone is too late to hold it back).
        if ctx.mute_notification_reply or getattr(ctx, "voice_consult_silent", False):
            return None, None, None, False
        stream_consumer = None
        # The streaming-TTS consumer is created on the outer loop thread before run_sync launches;
        # run_sync only reads it via the holder for delta-callback wiring.
        stts = ctx.streaming_tts_consumer_holder[0]
        from gateway.run_config_loaders import streaming_config_for_source
        scfg = streaming_config_for_source(self._runner, ctx.source)
        # display.platforms.<plat>.streaming may disable streaming per platform; None = follow global.
        plat_streaming = ctx.resolve_display_setting(ctx.user_config, platform_key, "streaming")
        # A loaded ``hold_stream`` transform rewrites this session's reply before the user may see it:
        # no drafts, edits, native stream or commentary bubbles; the rewrite goes out as one plain
        # final while the typing indicator runs (the agent also withholds every delta).
        held = stream_held()
        # show_reasoning keeps the 💭 block ABOVE the answer by sending them as one message: suppress
        # the final answer's live deltas so the normal combined send fires (reasoning prepended) rather
        # than streaming the answer and trailing the reasoning after it. Interim tool-progress
        # commentary is unaffected. LOCAL viewers stream normally (they read reasoning off their event
        # stream, never the projected block). getattr: a partial test runner has no resolver → stream.
        _resolve_reasoning = getattr(self._runner, "_show_reasoning_for_source", None)
        _reasoning_leads = bool(_resolve_reasoning(ctx.source)) if callable(_resolve_reasoning) else False
        from gateway.session_context import turn_replies_on_github  # a PR comment cannot be edited: no previews
        want_stream_deltas = (not held and not ctx.scheduled_heartbeat and not _reasoning_leads
                              and not turn_replies_on_github() and scfg.enabled_for(plat_streaming))
        # A finite (`-z`, `chat -q`) viewer prints only the terminal reply, like the classic quiet
        # CLI that never wired commentary. Commentary it cannot see must not be recorded as a
        # delivery, or a final that arrives as commentary (codex app-server) suppresses the reply.
        want_interim_messages = (bool(ctx.interim_assistant_messages_enabled) and not ctx.scheduled_heartbeat
                                 and not held and not _finite_viewer_turn())
        if want_stream_deltas or want_interim_messages:
            try:
                from gateway.stream_consumer import GatewayStreamConsumer
                adapter = self._runner._delivery_adapter_for(ctx.source)
                consumer_stream_deltas = want_stream_deltas and streams_reply_text(adapter)
                # Complete commentary messages need no editing.  Keeping them on the consumer
                # records what reached non-editable platforms, so an interim callback carrying
                # the final answer participates in final-send dedup.
                if adapter and (consumer_stream_deltas or want_interim_messages):
                    consumer_cfg, pause_typing_before_finalize = self._runner._build_stream_consumer_config(
                        ctx.source, scfg, adapter)
                    stream_consumer = GatewayStreamConsumer(
                        adapter=adapter, chat_id=ctx.source.chat_id, config=consumer_cfg,
                        metadata=ctx._status_thread_metadata,
                        on_new_message=(
                            (lambda: ctx.progress_queue.put(("__reset__",))) if ctx.progress_queue is not None else None
                        ),
                        on_before_finalize=pause_typing_before_finalize,
                        initial_reply_to_id=ctx.event_message_id, run_still_current=ctx._run_still_current,
                    )
                    ctx.stream_consumer_holder[0] = stream_consumer
                    # #105341: a consumer created only for interim commentary (text streaming off)
                    # is never fed the final reply's deltas — mark it so the duplicate-risk
                    # diagnostic in ``_run_agent_mark_streamed_delivery`` stays silent.
                    stream_consumer.stream_deltas_enabled = consumer_stream_deltas
            except Exception as err:
                logger.debug("Could not set up stream consumer: %s", err)
        # Deltas tee to the stream consumer (when text streaming is on) and to streaming TTS.
        delta_sinks = [
            sc for sc in (
                stream_consumer if stream_consumer and stream_consumer.stream_deltas_enabled else None,
                stts,
            ) if sc is not None
        ]
        stream_delta_cb = None
        local_viewer_route = getattr(ctx.source, "platform", None) == Platform.LOCAL
        segment_has_deltas = False
        if local_viewer_route:
            def seal_streamed_reply() -> None:
                nonlocal segment_has_deltas
                if (segment_has_deltas or ctx.queued_held_reply) and ctx._run_still_current():
                    # The follow-up owns message.complete. Seal streamed text or show the released reply once.
                    self._publish_execution("message.interim", {
                        "text": "" if segment_has_deltas else ctx.queued_held_reply, "already_streamed": segment_has_deltas})
                    segment_has_deltas = False
                    ctx.queued_held_reply = ""

            ctx.seal_streamed_reply = seal_streamed_reply

        if delta_sinks or self._approval_owner is not None:
            def stream_delta_cb(text: Optional[str]) -> None:
                nonlocal segment_has_deltas
                if not ctx._run_still_current():
                    return
                delivered = bool(delta_sinks)
                if text is not None:
                    delivered = self._publish_execution("message.delta", {"text": text}) or delivered
                    if text:
                        segment_has_deltas = True
                elif local_viewer_route and segment_has_deltas:
                    # The segment boundary (main's ``_stream_delta(None)`` closes the reply box
                    # before tool lines); messaging routes only close their native stream.
                    # Only emit when deltas were streamed into an unsealed segment — an empty
                    # pre-tool turn or one already sealed by ``message.interim`` has no open box.
                    segment_has_deltas = False
                    self._publish_execution("message.delta", {"text": None})
                for sink in delta_sinks:
                    sink.on_delta(text)
                if text is not None and (not delivered or _finite_viewer_turn()):
                    # Nobody the user is looking at saw this text: no live viewer/observer/adapter
                    # sink, or a finite (`-z`, `chat -q`) viewer, which prints the terminal reply
                    # only. The agent must treat it as undelivered, else a stream that dies here is
                    # stitched as a "partial delivery" nobody received (classic -q parity).
                    raise _NoStreamConsumer()

        def interim_assistant_cb(text: str, *, already_streamed: bool = False) -> None:
            nonlocal segment_has_deltas
            if not ctx._run_still_current():
                return
            unseen = False
            if str(text or "").strip():
                # Publish the in-process TUI's message.interim contract for both streamed and
                # unstreamed commentary so viewers seal the segment and advance TurnSegments.segment.
                # A messaging chat open in Desktop / Mobile has viewers too (#176879); its own adapter
                # still gets the text below, whoever is watching.
                # For unstreamed commentary (e.g. codex app-server without deltas), LocalSessionAdapter
                # publishes nothing, so count it as delivered only when a viewer or observer took it.
                payload = {"text": text, "already_streamed": bool(already_streamed)}
                published = self._publish_execution("message.interim", payload)
                segment_has_deltas = False
                if local_viewer_route and not already_streamed:
                    unseen = not published
            if stts is not None:
                # Flush accepted deltas; completed commentary is a separate speech segment.
                stts.on_delta(None)
                if not already_streamed:
                    stts.on_delta(text)
                    stts.on_delta(None)
            if unseen:
                return
            if stream_consumer is not None:
                # The agent's own streaming may be feeding an execution observer rather than this
                # adapter, so ``already_streamed`` alone does not mean the consumer saw the deltas.
                # Deduplicate only against deltas this consumer actually accepted; otherwise the
                # commentary would be dropped (``on_segment_break`` carries no text). A local route's
                # viewer is that adapter's only audience and already took the deltas through
                # ``message.delta``: handing it the text again records the streamed answer as a sent
                # commentary, so a final that repeats it is suppressed (message.complete "").
                if already_streamed and (stream_consumer.stream_deltas_enabled or local_viewer_route):
                    stream_consumer.on_segment_break()
                else:
                    stream_consumer.on_commentary(text)
            elif not already_streamed and ctx._status_adapter and str(text or "").strip():
                self._send_status_text(text, ctx._status_thread_metadata, "interim_assistant_callback scheduling error")

        return stream_consumer, stream_delta_cb, interim_assistant_cb, want_interim_messages


    # ── per-turn agent wiring ───────────────────────────────────────────────────────────────

    def _notice_callback_sync(self, notice) -> None:
        """Credits / out-of-band notices (usage bands, depletion, restored) fire from the agent's
        sync worker thread; hop onto the gateway loop. Fired-once latch lives on the cached agent."""
        from gateway.run import render_notice_line
        from gateway.warning_notifications import is_diagnostic_notice, render_notification
        from gateway.bot_peer_notices import automatic_notices_allowed
        if self._ctx.mute_notification_reply or not self._status_live() or not automatic_notices_allowed(self._ctx.source):
            return
        # A usage-window limit line repeats the turn's own reply, which carries the sentence and the
        # switch button (a chat message cannot be cleared, so it would only pile up). The 90% heads-up
        # is a desktop / terminal nudge; in a chat it is noise (/usage has the numbers).
        key = str(getattr(notice, "key", "") or "")
        if key == "credits.window_limit" or key.startswith("credits.window."):
            return
        diagnostic = is_diagnostic_notice(notice)
        def present():
            try:
                line = render_notice_line(notice)
                if key.startswith("credits."):
                    # Window plans (e.g. a paused plan's line): a chat's /topup has no credits settings.
                    from agent.plan_limits import portal_wording
                    line = portal_wording(line)
            except Exception:
                logger.debug("render_notice_line failed", exc_info=True)
                return
            if line:
                self._schedule(self._runner._deliver_platform_notice(self._ctx.source, line), "notice_callback delivery scheduling error")
        render_notification(present, platform=self._ctx.source.platform,
                            user_config=self._ctx.user_config, diagnostic=diagnostic)

    def _make_bg_review_callbacks(self):
        """(send, release): background-review messages ("💾 Memory updated") are held until the
        adapter's post-delivery hook releases them after the main response lands."""
        from gateway.run import _interim_metadata, _non_conversational_metadata
        ctx = self._ctx
        release_evt = threading.Event()
        pending: list[str] = []
        pending_lock = threading.Lock()

        owner = self._approval_owner
        local_viewer = owner is not None and getattr(ctx.source, "platform", None) == Platform.LOCAL

        def deliver(message: str) -> None:
            if local_viewer and owner is not None:
                # LocalSessionAdapter.send publishes nothing, so a local viewer only sees the
                # summary as the in-process TUI's review.summary frame. Not generation-fenced:
                # the review fork finishes after this turn's running claim has settled.
                authority, session_id, _generation = owner
                live = authority.sessions.get(session_id)
                if live is not None:
                    live.event_stream.publish(session_id, {"text": str(message)}, event_type="review.summary")
                return
            if self._status_live():
                self._send_status_text(
                    message,
                    _interim_metadata(_non_conversational_metadata(ctx._status_thread_metadata, platform=ctx.source.platform)),
                    "background_review_callback scheduling error",
                )

        def release() -> None:
            release_evt.set()
            with pending_lock:
                queued = list(pending)
                pending.clear()
            for message in queued:
                deliver(message)

        def send(message: str) -> None:
            if local_viewer and owner is not None:
                # The review fork reports from its own thread while the drain may still be
                # settling this turn. Hold the row until the authority published the turn's
                # message.complete (it clears the execution stamp only after that), the order
                # the in-process TUI produced. Never fenced: a late summary still reaches viewers.
                authority, session_id, generation = owner
                live = authority.sessions.get(session_id)
                deadline = time.monotonic() + 120
                while (live is not None and time.monotonic() < deadline
                       and live.event_stream.execution.get("execution_generation") == generation):
                    time.sleep(0.05)
                deliver(message)
                return
            if not self._status_live():
                return
            if not release_evt.is_set():
                with pending_lock:
                    if not release_evt.is_set():
                        pending.append(message)
                        return
            deliver(message)

        return send, release

    @staticmethod
    def _merge_turn_request_overrides(agent, turn_route) -> None:
        """Merge, never overwrite: init-time request overrides (e.g. a custom provider's extra_body)
        must survive every reused-agent turn. Drop only the PREVIOUS turn's routing overrides before
        layering this turn's, so stale per-turn values never linger."""
        overrides = dict(getattr(agent, "request_overrides", {}) or {})
        for key, value in (getattr(agent, "_gateway_turn_request_overrides", {}) or {}).items():
            if overrides.get(key) == value:
                overrides.pop(key, None)
        turn_overrides = dict(turn_route.get("request_overrides") or {})
        overrides.update(turn_overrides)
        agent.request_overrides = overrides
        agent._gateway_turn_request_overrides = turn_overrides

    def _wire_turn_agent_callbacks(self, agent, turn_route, reasoning_config,
                                   stream_delta_cb, interim_assistant_cb, want_interim_messages):
        """Per-message state (callbacks, reasoning, voice route) — never baked into the cached agent."""
        ctx = self._ctx
        runner = self._runner
        agent._notification_config = ctx.user_config
        agent._notification_platform = ctx.source.platform
        # ALWAYS attached (never gated to None): its body gates each event class, and subagent-
        # failure notices must fire even with tool_progress/thinking off.
        agent.tool_progress_callback = ctx.progress_callback
        # Discord's one-time voice ack and Slack's task cards both ride the authoritative start
        # callback, so neither infers identity from tool names.
        agent.tool_start_callback = (
            (ctx.native_tool_start_callback or ctx.voice_ack_callback)
            if (ctx._voice_ack_guild[0] is not None or ctx._native_slack_task_cards) else None
        )
        agent.tool_complete_callback = ctx.native_tool_complete_callback if ctx._native_slack_task_cards else None
        if self._approval_owner is not None:
            agent.tool_start_callback = self.combined_tool_start_callback
            agent.tool_complete_callback = self.combined_tool_complete_callback
        agent.step_callback = ctx._step_callback_sync if (ctx._hooks_ref.loaded_hooks or self._approval_owner is not None) else None
        agent.stream_delta_callback = stream_delta_cb
        agent.interim_assistant_callback = interim_assistant_cb if want_interim_messages else None
        from gateway.run_turn_progress import local_viewer_turn
        agent.status_callback, agent.notice_callback = ctx._status_callback_sync, (
            self._local_notice_callback_sync if local_viewer_turn(self) else self._notice_callback_sync)
        from gateway.slash_access import is_private_chat
        agent._shared_chat_turn = not local_viewer_turn(self) and not is_private_chat(ctx.source)
        agent.reasoning_callback = None  # per turn: a reused agent never keeps an earlier API turn's sink
        if self._approval_owner is not None:
            from gateway.session_api_turn import api_execution, wire_api_observers
            if api_execution.get() is not None:
                # The API request's SSE observes reasoning/status/commentary through its admission.
                wire_api_observers(agent, self._approval_owner, want_interim_messages)
        # A platform send can't be retracted; a local viewer withdraws the keyed notice.
        agent.notice_clear_callback = self._local_notice_clear_callback_sync if local_viewer_turn(self) else None
        agent.event_callback = ctx._event_callback_sync
        from gateway.session_usage import idle_usage_publisher  # kept past the turn: keep-alives fire between turns
        # Every turn keeps its cache deadline current: a messaging chat opened in a local viewer
        # reads the same keep-alive frame a local route's own viewer does.
        agent.prompt_cache_callback = idle_usage_publisher(self._approval_owner, agent)
        agent.reasoning_config, agent.service_tier = reasoning_config, turn_route.get("service_tier")
        _load_daybreak = getattr(runner, "_load_daybreak", None)  # absent on minimal test runners
        agent.daybreak = callable(_load_daybreak) and _load_daybreak(ctx.source) is True
        _surface = getattr(runner, "_daybreak_surface", None)  # read by Daybreak delegation routes
        agent.daybreak_surface = callable(_surface) and _surface(ctx.source) is True
        self._merge_turn_request_overrides(agent, turn_route)
        from gateway.session_surface import arm_surface_turn
        # auxiliary.voice_chat route (a voice note, or an admission committed as a voice turn) and
        # this turn's must-deliver notes; a managed worker arms its agent through the same helper.
        self._turn_notes = runner._consume_pending_turn_sidecar_notes(ctx.session_key)
        arm_surface_turn(agent, self._turn_notes, voice_turn=ctx.voice_turn,
                         spoken_reply=runner._reply_will_be_spoken(ctx.source, "voice" if ctx.voice_turn else "text"))
        agent.background_review_callback, bg_release = self._make_bg_review_callbacks()
        # Register the release hook on the adapter so base.py's finally block fires it after the
        # main response is delivered.
        if ctx._status_adapter and ctx.session_key:
            if getattr(type(ctx._status_adapter), "register_post_delivery_callback", None) is not None:
                ctx._status_adapter.register_post_delivery_callback(ctx.session_key, bg_release, generation=ctx.run_generation)
            else:
                pdc = getattr(ctx._status_adapter, "_post_delivery_callbacks", None)
                if pdc is not None:
                    pdc[ctx.session_key] = bg_release
        # display.memory_notifications: off | on (generic "💾 Memory updated", default) | verbose.
        # `display:` present-but-null yields None, not the {} default (same `or {}` guard as
        # display_config.py / runtime_footer.py).
        mem_notif = (ctx.user_config.get("display") or {}).get("memory_notifications")
        if isinstance(mem_notif, bool):
            mem_notif = "on" if mem_notif else "off"
        agent.memory_notifications = str(mem_notif).lower() if mem_notif else "on"
        agent.clarify_callback = self._clarify_callback_sync
        from gateway.run_turn_runner_clarify_delivery import clarify_context_sink
        # A finite (`chat -q`) viewer answers clarify headless and prints only the final reply.
        agent.clarify_context_callback = (
            None if want_interim_messages or _finite_viewer_turn() else clarify_context_sink(self))
        # A muted (notification-only) turn's presentation is ``notification_turn``'s alone: it clears
        # every presentation callback around ``run_conversation`` (``_run_conversation_with_approval``).
        # Thinking between tool calls rides ``tool_progress_callback`` gated by ``ctx._thinking_enabled``.
        ctx.agent_holder[0] = agent  # interrupt support
        if self._approval_owner is not None:
            authority, owner_id, generation = self._approval_owner
            authority.adopt_agent(owner_id, generation, agent)
        # The titler fires from the turn prologue, so attach the rename lane before the run.
        self._attach_session_title_callback(agent, ctx)
        # Publish turn ownership for /stop, /new, disconnect and shutdown interrupts; older session
        # processes are outside this baseline and remain alive.
        agent._process_owner_home = ctx.process_home  # first: an interrupt that sees the task id reads it
        agent._gateway_turn_process_task_id, agent._gateway_turn_process_baseline = ctx.process_task_id, ctx.process_baseline
        ctx.tools_holder[0] = getattr(agent, "tools", None)  # transcript logging

    # ── blocking prompts from the agent thread (approval / clarify) ─────────────────────────

    def _close_native_stream_boundary(self, reason: str, placeholder: str | None = None, reopen: bool = False) -> bool:
        """Native-streaming platforms (e.g. WeCom): an interrupting interaction (approval or clarify
        prompt) must finalize the current stream first, or post-interaction output keeps updating the
        OLD bubble above the prompt. Runs on the agent thread; the consumer serializes via its queue."""
        sc = self._stream_consumer()
        if not (sc and getattr(sc, "_use_native_streaming", False)):
            return True
        cancelled_flag = None
        try:
            boundary = sc.close_for_approval_prompt(placeholder, reason=reason, reopen=reopen)
            # Returns (future, cancelled_flag) or just a future.
            if isinstance(boundary, tuple):
                boundary, cancelled_flag = boundary
            if not hasattr(boundary, "result"):
                return True
            ok = boundary.result(timeout=10)
            if not ok:
                logger.warning(
                    "%s boundary failed to close stream properly — "
                    "prompt may still appear in typing bubble", reason,
                )
            return bool(ok)
        except (TimeoutError, Exception) as err:
            if cancelled_flag is not None:
                cancelled_flag["cancelled"] = True
            logger.warning("%s boundary timed out or failed: %s", reason, err)
            return False

    async def _send_shared_clarify(self, entry, **kwargs):
        from gateway.run_turn_runner_clarify_delivery import (
            await_clarify_context, clarify_card_still_wanted, deliver_clarify, withdrawn_result)
        await await_clarify_context(self)
        if not clarify_card_still_wanted(self, entry):
            return withdrawn_result()  # cancelled or reset while the explanation was sending
        return await deliver_clarify(self, entry, self._ctx._status_adapter.send_clarify(**kwargs))

    def _clarify_callback_sync(self, questions) -> dict:
        """Answer the clarify tool's questions (clarify_tool's synchronous contract): one card per
        question, stop at the first the user never answers. The stream/typing re-arm waits for the
        last question — between two cards it only opens a bubble the next boundary closes."""
        from gateway.run_turn_runner_clarify_delivery import UNDELIVERED, UNDELIVERED_DECLINED, UNDELIVERED_NO_SURFACE
        from approval.clarify_gateway import CANCELLED, SKIPPED
        if _finite_viewer_turn():
            # `chat -q` / `-z`: the viewer detaches on the first prompt, so nobody can answer.
            # Answer headless at once, as main's _single_query_clarify_callback did in process.
            from gateway.session_finite import finite_clarify_reply
            return finite_clarify_reply()
        from gateway.session_cli_turn import clarify_batch_turn
        if clarify_batch_turn(self):
            # Main's batch panel (classic CLI, Ink TUI) shows every question at once: one request.
            from gateway.session_clarify_batch import ask_clarify_batch
            return ask_clarify_batch(self, questions)
        answers: dict[str, Any] = {}
        reply: dict[str, Any] = {"answers": answers, "outcome": "submitted"}
        last = len(questions) - 1
        # The typed-"skip" hint is for messaging adapters, where a chat reply answers the card. A local
        # viewer (TUI / Desktop / CLI) renders main's modal with its own skip control, unhinted.
        platform = getattr(getattr(self._ctx, "source", None), "platform", None)
        hint = "" if platform == Platform.LOCAL else f"\n{t('gateway.clarify.skip_hint')}"
        for index, entry in enumerate(questions):
            question = f"{entry['question']}{hint}"
            raw, answered = self._ask_clarify_question(
                question, entry["choices"], bool(entry["multi_select"]), rearm=index == last)
            if raw == CANCELLED:
                reply["outcome"] = "cancelled"
                break
            if not answered:
                # The surface's own no-answer text ("could not be delivered", "did not respond
                # within Nm") rides along as ``notice``: blank answers alone read as user
                # inactivity, which is the misreport #112684 describes for an undelivered card.
                undelivered = raw in (UNDELIVERED, UNDELIVERED_DECLINED, UNDELIVERED_NO_SURFACE)
                reply.update(outcome="undelivered" if undelivered else "timed_out", notice=raw)
                break
            answers[entry["qid"]] = None if raw == SKIPPED else raw
        return reply

    def _ask_clarify_question(self, question, choices, multi_select, rearm: bool = True) -> tuple[str, bool]:
        """One card: register, send, wait, then retire it (no answer) or re-arm (answer).
        Returns ``(response, answered)``; the caller decides what "no answer" means."""
        from gateway.run_turn_runner_clarify_delivery import (
            UNDELIVERED_NO_SURFACE, _clarify_send_then_wait, deliver_clarify, text_fallback_coro)
        from approval import clarify_gateway as clarify_mod, gate
        import uuid
        ctx = self._ctx
        if not ctx._status_adapter:
            # Nothing can render the question: say so, or the batch's blank answers read as
            # user inactivity (#112684).
            return UNDELIVERED_NO_SURFACE, False
        session_key = ctx.session_key or ""
        clarify_id = uuid.uuid4().hex[:10]
        choices = list(choices) if choices else None
        send_kwargs = dict(
            chat_id=ctx._status_chat_id, question=question, choices=choices, clarify_id=clarify_id,
            session_key=session_key, metadata=ctx._status_thread_metadata,
        )

        def _text_fallback():
            """Schedule the plain-text prompt when the native card cannot render; None = no such path."""
            coro = text_fallback_coro(ctx._status_adapter, **send_kwargs)
            if coro is None:
                return None
            sent = self._schedule(deliver_clarify(self, entry, coro), "Clarify text fallback failed to schedule")
            if sent is None:
                coro.close()  # the scheduler closed only the wrapper
            return sent
        # Serialize with abandonment withdrawal: either it clears this question or we never ask.
        with gate._lock:
            if turn_abandoned(ctx):
                return clarify_mod.CANCELLED, False
            entry = clarify_mod.register(
                clarify_id=clarify_id, session_key=session_key, question=question, choices=choices,
                multi_select=bool(multi_select),
            )
        # Unlike approval, clarify passes reopen=True so the continuation re-opens a native stream
        # below the question; if the re-seed fails the consumer degrades to send() automatically.
        self._close_native_stream_boundary("Clarify", t("gateway.clarify.native_stream_placeholder"), reopen=True)
        # Pause typing: a "thinking..." status must not obscure the prompt or block an "Other" reply
        # on platforms that disable input while typing (Slack Assistant).
        with suppress(Exception):
            ctx._status_adapter.pause_typing_for_chat(ctx._status_chat_id)
        # Ordering barrier: flush buffered assistant prose BEFORE the poll, which goes out on a
        # separate agent-thread-blocking path and would otherwise render ABOVE its own explanation.
        # Best-effort + short timeout so the agent thread never hangs if the consumer isn't running.
        flush = getattr(self._stream_consumer(), "flush_pending_sync", None)
        try:
            if callable(flush):
                flush(timeout=3.0)
        except Exception:
            logger.debug("Stream-consumer flush before clarify prompt failed", exc_info=True)
        fut = self._schedule(
            self._send_shared_clarify(entry, **send_kwargs),
            "Clarify send failed to schedule",
        )
        # Boundary rule (see _approval_send_outcome): a send timeout is AMBIGUOUS — the card may
        # have posted with a late ack. Only a definitive failure tears down the registration;
        # ambiguous falls through to the bounded wait so a late reply resolves. A definitive
        # failure — immediate or late — retries once as plain text before giving up.
        response, answered = _clarify_send_then_wait(
            fut, clarify_id=clarify_id, session_key=session_key, clarify_mod=clarify_mod,
            fallback=_text_fallback)
        if self._approval_owner is not None:
            authority, session_id, generation = self._approval_owner
            authority.sessions[session_id].controls.snapshot(session_id, generation)
            from gateway.session_prompt_restore import settle_prompt
            settle_prompt(authority, session_id, clarify_id)  # the wait ended: a later owner must not restore it
        # Branch on the explicit flag, never on the text: a real answer can start with '[' (a
        # "[A] staging" label, "[urgent] ..." free text) and must not be mistaken for a sentinel.
        if not answered:
            # No answer arrived (timeout, /new, run end): retire the native card so it stops
            # looking answerable. Adapters without a persistent card have no such method.
            retire = getattr(type(ctx._status_adapter), "retire_clarify_card", None)
            if callable(retire):
                self._schedule(
                    retire(ctx._status_adapter, clarify_id, _clarify_expired_notice()),
                    "Clarify card retire failed to schedule")
        elif rearm:
            # Reopen typing IMMEDIATELY, not on the LLM's first post-answer token (native streaming
            # otherwise re-seeds lazily on the first delta: ~48s of dead air). request_reopen_seed is
            # a no-op outside the reopen-pending native state.
            sc = self._stream_consumer()
            if sc is not None:
                try:
                    sc.request_reopen_seed()
                except Exception:
                    logger.debug("request_reopen_seed after clarify answer failed", exc_info=True)
            try:
                ctx._status_adapter.resume_typing_for_chat(ctx._status_chat_id)
            except Exception:
                logger.debug("resume_typing_for_chat after clarify answer failed", exc_info=True)
        return response, answered

    def _approval_notify_sync(self, approval_data: dict) -> None:
        if self._approval_owner is not None:
            authority, session_id, generation = self._approval_owner
            authority.check_approval_generation(session_id, generation)
        # A native decline must finish before any observer can authorize work.
        self._render_approval_sync(approval_data)
        if self._approval_owner is not None:
            from gateway import local_viewer_events
            authority.register_approval(session_id, generation, self._ctx.session_key, approval_data,
                                        timeout_s=local_viewer_events.prompt_timeout_s(self, "approval"))

    def _render_approval_sync(self, approval_data: dict, *, background=False) -> None:
        """Send the approval request from the agent thread: the adapter's interactive button
        approvals (``send_exec_approval``) when available, else plain text with ``/approve`` steps."""
        from gateway.run import _approval_send_outcome, _interim_metadata, _redact_approval_command
        from gateway.run_turn_runner_approval_settle import register_timeout_notice
        from gateway.run_turn_runner_approval_text import approval_text_prompt, kind_and_body
        from gateway.approval_actor import request_audience_line
        ctx = self._ctx
        adapter = ctx._status_adapter
        # Slack's assistant_threads_setStatus disables the compose box, so the user can't type
        # /approve while "is thinking..." shows. Pausing stops _keep_typing re-setting it; resumed
        # in approve/deny.
        if not background:
            adapter.pause_typing_for_chat(ctx._status_chat_id)
            self._close_native_stream_boundary("Approval")
        # Redact credentials before display: the raw command string can carry secrets. Both the button and plain-text paths use this value.
        cmd = _redact_approval_command(approval_data.get("command", ""))
        desc = _redact_approval_command(approval_data.get("description")) or ea_default_reason_text()
        # Which policy asked rides as the reason's tail, budgeted last on both renders: it is left out
        # before the command preview is cut, so it can never make a prompt Deny-only.
        why = _redact_approval_command(approval_data.get("why") or "")
        # The user may be away from the screen while a realtime supervisor consult runs.
        if getattr(getattr(self, "_runner", None), "_voice_realtime_controllers", None):
            self._runner._notify_voice_realtime_blocked(ctx, "Hermes needs your approval in Discord.")
        flags = {k: approval_data.get(k, d) for k, d in (("allow_permanent", True), ("allow_session", True), ("smart_denied", False))}
        kind, cmd = kind_and_body(approval_data, cmd, desc)  # a schedule card shows the job, not a command
        audience = request_audience_line(ctx.session_key or "", approval_data.get("request_id"))

        # Check approval delegation — route to admin if enabled
        _delegation_prompted = False
        try:
            from gateway.approval_delegation import (
                is_delegation_enabled, is_admin_user, get_admins,
                register_delegation, delivery_adapter_for_platform, source_profile,
            )
            if is_delegation_enabled():
                _approval_session_key = ctx.session_key or ""
                _src_plat = ctx.source.platform.value if hasattr(ctx.source.platform, "value") else str(ctx.source.platform)
                _src_uid = str(ctx.source.user_id or "")

                if not is_admin_user(_src_plat, _src_uid):
                    from gateway.config import Platform as _Plat
                    _user_name = ctx.source.user_name or ctx.source.user_id or "unknown"
                    # The admin's bot is the one THIS profile delivers through (native
                    # adapter, else a Relay fronting it) — never the primary bot for a
                    # secondary profile on a multiplexed gateway.
                    _deleg_profile = source_profile(ctx.source)

                    # Try each admin until one succeeds
                    for _admin in get_admins():
                        _admin_plat_enum = None
                        try:
                            _admin_plat_enum = _Plat(_admin["platform"])
                        except (ValueError, KeyError):
                            continue

                        _admin_adapter = delivery_adapter_for_platform(
                            self._runner, _admin_plat_enum, _deleg_profile,
                            chat_id=_admin["chat_id"])
                        if not _admin_adapter:
                            continue

                        _admin_chat_id = _admin["chat_id"]

                        # Send approval to admin — prefer button-based
                        # (send_exec_approval) when the adapter supports
                        # it; fall back to plain text otherwise. Button UX
                        # additionally requires the adapter to enforce the
                        # delegated admin's identity on clicks (adapters
                        # without that gate get text /approve instead,
                        # which always runs is_admin_user).
                        _sent = False
                        _admin_card_id = None
                        _declined = False
                        if (getattr(type(_admin_adapter), "send_exec_approval", None) is not None
                                and self._adapter_has_admin_identity_gate(_admin_adapter)):
                            try:
                                _deleg_desc = f"[Delegation] {_user_name} ({_src_plat}): {desc}"
                                _admin_fut = self._schedule(
                                    with_approval_kind(kind, _admin_adapter.send_exec_approval(
                                        chat_id=_admin_chat_id,
                                        command=cmd,
                                        session_key=_approval_session_key,
                                        description=card_reason_with_why(
                                            _admin_adapter, cmd, _deleg_desc, why,
                                            flags["smart_denied"], audience),
                                        # Pin the card to the exact request it answers, as the
                                        # in-session path does; without it the admin's click falls
                                        # back to FIFO resolution within the session.
                                        request_id=approval_data.get("request_id"),
                                        admin_user_id=_admin.get("user_id"),
                                        **({"audience": audience} if audience else {}),
                                        **flags,
                                    )),
                                    "Delegation button-approval send error",
                                )
                                _admin_outcome = _approval_send_outcome(_admin_fut, timeout=15)
                                if _admin_outcome == "sent":
                                    _sent = True
                                    _admin_result = _settled_result(_admin_fut, _admin_outcome)
                                    _admin_card_id = getattr(_admin_result, "message_id", None)
                                elif _admin_outcome == "ambiguous":
                                    # Timeout != failure: the admin card may have posted with a late
                                    # ack. Treat it as delivered — never re-send a duplicate prompt
                                    # (same contract as the in-session card path).
                                    logger.warning(
                                        "[approval-delegation] Admin card send timed out (may have posted) — "
                                        "treating as delivered, not re-sending")
                                    _sent = True
                                elif _admin_outcome == "declined":
                                    # The connector authorized and REFUSED this destination: re-sending
                                    # the same content as text there is the egress leak that verdict
                                    # exists to stop. Do not fall back to text for this admin.
                                    logger.warning(
                                        "[approval-delegation] Admin card DECLINED by connector egress "
                                        "guard — not falling back to text at this destination")
                                    _declined = True
                                else:
                                    logger.warning("[approval-delegation] Admin card send failed, trying text fallback")
                            except Exception as _btn_err:
                                logger.debug("[approval-delegation] Button send failed, falling back to text: %s", _btn_err)

                        if not _sent and not _declined:
                            # Fallback: plain text approval prompt through the SAME
                            # shared renderer the in-session path uses (destination
                            # adapter's typed prefix, budget/cut rules and Deny-only
                            # marking), plus the request id the delegated typed
                            # handler accepts as a selector when several wait.
                            _admin_msg = ""
                            try:
                                _admin_prefix = getattr(_admin_adapter, "typed_command_prefix", "/")
                                _deleg_desc = f"[Delegation] {_user_name} ({_src_plat}): {desc}"
                                with approval_kind_scope(kind):
                                    _admin_msg = approval_text_prompt(
                                        _admin_adapter, _admin_chat_id, _approval_session_key,
                                        approval_data.get("request_id"), cmd, _deleg_desc,
                                        _admin_prefix, why, audience=audience, **flags)
                                _rid = str(approval_data.get("request_id") or "")
                                if _rid:
                                    from agent.i18n import t as _t
                                    _hint = _t("gateway.approval_delegation.selector_hint",
                                               request_id=_rid, prefix=_admin_prefix)
                                    if _hint and not _hint.startswith("gateway."):
                                        _admin_msg = f"{_admin_msg}\n{_hint}"
                            except Exception as _render_err:
                                logger.debug(
                                    "[approval-delegation] shared text renderer failed: %s", _render_err)
                            if not _admin_msg:
                                _admin_msg = (
                                    f"🔐 Approval Delegation — Dangerous command requires admin approval\n"
                                    f"User: {_user_name} (from {_src_plat})\n"
                                    f"Reason: {desc}\n"
                                    f"```\n{cmd}\n```\n"
                                    f"Reply /approve to approve | /deny to reject"
                                )
                            try:
                                _admin_fut = self._schedule(
                                    _admin_adapter.send(
                                        _admin_chat_id,
                                        _admin_msg,
                                        metadata=_interim_metadata({"is_approval_prompt": True}),
                                    ),
                                    "Delegation text-send error",
                                )
                                _admin_outcome = _approval_send_outcome(_admin_fut, timeout=15)
                                if _admin_outcome in ("sent", "ambiguous"):
                                    _sent = True
                                elif _admin_outcome == "declined":
                                    logger.warning(
                                        "[approval-delegation] Admin text prompt DECLINED by connector egress guard")
                                    _declined = True
                                else:
                                    _sent = False
                            except Exception as _txt_err:
                                logger.warning("[approval-delegation] Text send also failed: %s", _txt_err)
                                _sent = False

                        if _declined:
                            logger.warning(
                                "[approval-delegation] Failed to send to admin %s:%s (declined)",
                                _admin["platform"], _admin_chat_id)
                            continue  # Try next admin; never re-send to a refused destination

                        if _sent:
                            # The admin holds a live prompt now: a failure below must NOT fall
                            # through to a local prompt (that would leave the user and the
                            # admin both able to resolve the same approval).
                            _delegation_prompted = True
                            try:
                                register_delegation(
                                    admin_platform=_admin["platform"],
                                    admin_chat_id=_admin_chat_id,
                                    session_key=_approval_session_key,
                                    user_platform=_src_plat,
                                    user_chat_id=str(ctx.source.chat_id or ""),
                                    user_chat_meta=ctx._status_thread_metadata,
                                    command=cmd,
                                    description=desc,
                                    request_id=approval_data.get("request_id"),
                                    profile=_deleg_profile,
                                )
                            except Exception as _reg_err:
                                logger.error(
                                    "[approval-delegation] Failed to record delegation after the admin "
                                    "prompt was sent — not falling back to a local prompt: %s", _reg_err)
                                return
                            try:
                                from approval.gate import add_gateway_approval_delegated_admin
                                add_gateway_approval_delegated_admin(
                                    _approval_session_key, approval_data.get("request_id"),
                                    _admin.get("user_id"))
                            except Exception as _auth_err:
                                logger.debug("[approval-delegation] authority hook failed: %s", _auth_err)
                            try:
                                from gateway.approval_delegation import register_delegation_settle
                                register_delegation_settle(
                                    runner=self,
                                    admin_platform=_admin["platform"],
                                    admin_chat_id=_admin_chat_id,
                                    session_key=_approval_session_key,
                                    request_id=approval_data.get("request_id"),
                                    admin_adapter=_admin_adapter,
                                    card_message_id=_admin_card_id,
                                    command=cmd,
                                    description=desc,
                                    timeout_s=approval_data.get("timeout_s"),
                                    profile=_deleg_profile,
                                )
                            except Exception as _lc_err:
                                logger.debug("[approval-delegation] lifecycle hook failed: %s", _lc_err)
                            logger.info(
                                "[approval-delegation] Redirected approval to admin %s:%s",
                                _admin["platform"], _admin_chat_id,
                            )
                            return  # Successfully sent to admin
                        logger.warning(
                            "[approval-delegation] Failed to send to admin %s:%s",
                            _admin["platform"], _admin_chat_id)
                        continue  # Try next admin

                    logger.warning("[approval-delegation] All admins unreachable, falling back to user")
        except Exception as _deleg_err:
            if _delegation_prompted:
                logger.error(
                    "[approval-delegation] Post-send failure — not falling back to a local prompt: %s",
                    _deleg_err)
                return
            logger.debug("[approval-delegation] Check failed, proceeding normally: %s", _deleg_err)

        # Check the *class*, not the instance — MagicMock auto-creates attributes in tests.
        if _renders_exec_approval_buttons(type(adapter)):
            try:
                fut = self._schedule(
                    with_approval_kind(kind, adapter.send_exec_approval(
                        chat_id=ctx._status_chat_id, command=cmd, session_key=ctx.session_key or "",
                        description=card_reason_with_why(adapter, cmd, desc, why, flags["smart_denied"], audience),
                        metadata=ctx._status_thread_metadata,
                        request_id=approval_data.get("request_id"), **flags,
                        **({"audience": audience} if audience else {}),
                    )),
                    "send_exec_approval scheduling error",
                )
                if fut is None:
                    raise RuntimeError("send_exec_approval: loop unavailable")
                outcome = _approval_send_outcome(fut, timeout=15)
                if outcome == "sent":
                    # Delivery receipt (#138133): an acked card was the one silent outcome. The destination is the
                    # REQUESTED one: an adapter's stale-thread fallback may land it elsewhere (logged there). Never the command text.
                    logger.info("Exec approval card delivered (message_id=%s, request_id=%s, session=%s, requested_chat=%s, requested_thread=%s)",
                                getattr(fut.result(timeout=0), "message_id", None), approval_data.get("request_id"),
                                ctx.session_key, ctx._status_chat_id, (ctx._status_thread_metadata or {}).get("thread_id"))
                    # Without this, a card whose timer runs out keeps live buttons and nobody
                    # learns the command did NOT run (only the TUI registered a settle hook).
                    register_timeout_notice(
                        self, approval_data, command=cmd,
                        card_message_id=getattr(fut.result(timeout=0), "message_id", None))
                    return
                if outcome == "ambiguous":
                    # Timeout ≠ failure: the card may have posted with a late ack. The prompt
                    # registration stays alive so a tap still resolves; re-sending made duplicate
                    # cards + orphaned "/approve: nothing pending".
                    logger.warning(
                        "Button-based approval send timed out — treating "
                        "as possibly-delivered (no re-send; the prompt "
                        "stays armed for a late tap)"
                    )
                    return
                if outcome == "declined":
                    # P5(b): the connector AUTHORIZED this destination and
                    # refused it. The text fallback below re-sends the same
                    # content to the same chat, which would turn a refused
                    # button card into a delivered plain-text one — the exact
                    # leak the egress guard exists to stop. A decline is
                    # definitive, so unlike `ambiguous` the registration is
                    # torn down; unlike `failed`, nothing is re-sent.
                    logger.warning(
                        "Button-based approval DECLINED by the connector's "
                        "egress guard — not falling back to text (the "
                        "destination is not approved for this connection)"
                    )
                    # RAISE, do not return. This function is the notify_cb for
                    # `_await_gateway_decision`, which already has a correct
                    # undeliverable path: a raising notify drops the queue entry
                    # and returns `notify_failed`, unblocking the tool. Returning
                    # quietly suppressed the text fallback (right) but left the
                    # CENTRAL approval entry pending (wrong) — the dangerous
                    # command then blocked until the approval timeout. My earlier
                    # comment claimed the registration was torn down; only the
                    # adapter's private prompt map was.
                    raise _ExecApprovalDeclined(
                        "exec approval undeliverable: connector egress declined "
                        "this destination"
                    )
                logger.warning("Button-based approval failed (send returned error), falling back to text")
            except _ExecApprovalDeclined:
                # Must escape this handler: the fallback below is a text send to
                # the destination the connector just refused.
                raise
            except Exception as e:
                logger.warning("Button-based approval failed, falling back to text: %s", e)
        # Plain-text prompt with the adapter's typed prefix (e.g. `!approve`): typed "/" is blocked
        # in Slack threads and reserved by Matrix clients.
        with approval_kind_scope(kind):
            msg = approval_text_prompt(adapter, ctx._status_chat_id, ctx.session_key or "", approval_data.get("request_id"),
                                       cmd, desc, getattr(adapter, "typed_command_prefix", "/"), why,
                                       audience=audience, **flags)
        try:
            # Mark as approval prompt: WeCom routes it through the control lane and Telegram pushes it
            # in "important" mode (#132516). Never ``notify`` — A2A reads that as the turn-final reply.
            metadata = {**(ctx._status_thread_metadata or {}), "is_approval_prompt": True}
            fut = self._schedule(
                adapter.send(ctx._status_chat_id, msg, metadata=_interim_metadata(metadata)), "Approval text-send scheduling error",
            )
            # A receipt that times out (or a lost ack) is AMBIGUOUS, not a failure: the prompt may be
            # on screen, so it stays armed for a typed /approve, exactly like the card path above.
            outcome = _approval_send_outcome(fut, timeout=15)
            if fut is not None:
                res = _settled_result(fut, outcome)
                # Text-lane receipt (#138133): a card failure lands here, and a failed fallback was silent too.
                # A local chat's adapter sends nothing, so its acknowledgement is not a receipt.
                if not getattr(type(adapter), "ACKS_WITHOUT_DELIVERY", False):
                    logger.log(logging.INFO if outcome == "sent" else logging.WARNING,
                               "Exec approval text prompt send (success=%s, outcome=%s, message_id=%s, error=%s, request_id=%s, session=%s)",
                               getattr(res, "success", None), outcome, getattr(res, "message_id", None), getattr(res, "error", None),
                               approval_data.get("request_id"), ctx.session_key)
                # No card to edit on the text path: the prompt has no buttons to drop and carries
                # the /approve instructions, so the timeout notice is posted as a new message.
                register_timeout_notice(self, approval_data, command=cmd, card_message_id=None)
            if background and outcome not in ("sent", "ambiguous"):
                # Nobody else can still show a background child's prompt: undelivered fails it closed.
                raise (_ExecApprovalDeclined if outcome == "declined" else RuntimeError)(
                    "Approval notification was not delivered")
        except Exception as e:
            logger.error("Failed to send approval request: %s", e)
            if background:
                raise

    # ── run_sync phases ─────────────────────────────────────────────────────────────────────

    def _load_turn_history(self, agent, reused_cached_agent):
        from gateway.run import _build_gateway_agent_history, _message_timestamps_enabled, _select_cached_agent_history
        from gateway.run_media_append import _collect_history_media_paths
        ctx = self._ctx
        from gateway.session_api_turn import api_execution
        api = api_execution.get()
        self._live_resume_history = None
        if api is not None and api['history'] is not None:
            history = api['history']
            if api.get('resume_unanswered'):
                from agent.session_persistence import resume_unanswered_history
                history = resume_unanswered_history(list(history), api['content'], agent)
            self._live_resume_history = history
            return history, None, _collect_history_media_paths(history)
        # Transcript rows ({role, content, timestamp}) lose timestamps; interrupt-path agent messages
        # (tool_calls/tool_call_id/reasoning) pass through intact so the API sees valid assistant→tool
        # sequences. Telegram observed=True rows are withheld from replayable history and attached to
        # the current addressed message as API-only context.
        agent_history, observed_group_context = _build_gateway_agent_history(
            ctx.history, channel_prompt=ctx.channel_prompt, inject_timestamps=_message_timestamps_enabled(ctx.user_config),
        )
        # FTS write-corruption guard: if persistence failed silently the reloaded transcript is stale
        # while the SAME cached agent still holds the live conversation (same-session amnesia). Only
        # for a reused agent bound to this exact session_id.
        # Replacing the live transcript with that shorter copy causes immediate same-session amnesia. See
        # #50502.
        if reused_cached_agent and getattr(agent, "session_id", None) == ctx.session_id:
            selected = _select_cached_agent_history(agent_history, getattr(agent, "_session_messages", None))
            # Consecutive lagging turns per session (cleared on /new): one lag is a blip, a streak
            # is the #114266 write outage and must escalate past a repeating WARNING.
            streaks = getattr(self._runner, "_transcript_lag_streaks", None)
            if streaks is None:  # tests may build bare runners
                streaks = self._runner._transcript_lag_streaks = {}
            if selected is not agent_history:
                streak = streaks[ctx.session_key] = streaks.get(ctx.session_key, 0) + 1
                log = logger.error if streak >= _TRANSCRIPT_LAG_ESCALATION_TURNS else logger.warning
                log(
                    "Persisted transcript lagged live cached history for "
                    "session %s (disk=%d, memory=%d, consecutive_turns=%d); preserving live "
                    "conversation context (possible FTS write corruption)%s",
                    ctx.session_key, len(agent_history), len(selected), streak,
                    "; state.db is not receiving this session's writes and needs operator attention"
                    if streak >= _TRANSCRIPT_LAG_ESCALATION_TURNS else "",
                )
                # The resume note reads the uncanonicalized copy: canonicalization drops or rewrites
                # unanswered calls.
                self._live_resume_history = selected
                # The live history bypassed _build_gateway_agent_history's cleanup — re-apply
                # the full canonicalization so no replay transform can slip through.
                agent_history = canonicalize_replay_history(selected)
            else:
                streaks.pop(ctx.session_key, None)
        # MEDIA paths already in history are excluded from this turn's extraction (compression-safe).
        return agent_history, observed_group_context, _collect_history_media_paths(agent_history)

    def _prepend_pending_note(self, attr: str) -> None:
        """Consume a one-shot per-session note (model switch, /reload skills) into the NEXT user
        message. Nothing hits the transcript out-of-band, so alternation stays intact."""
        ctx = self._ctx
        notes = getattr(self._runner, attr, None)
        note = notes.pop(ctx.session_key, None) if notes and ctx.session_key and ctx.session_key in notes else None
        if note:
            ctx.message = note + "\n\n" + ctx.message

    def _resume_note_interactive(self) -> bool:
        """Interactive platforms report the restore and ask what next; event platforms (webhook,
        API server) continue the work — nobody is present to answer."""
        return bool(getattr(self._runner._delivery_adapter_for(self._ctx.source), "interactive_resume", True))

    def _prepare_turn_message(self, agent_history):
        """Prepend recovery/notice guidance to ``ctx.message``.

        Returns (persist_user_message_override, persist_user_timestamp_override): real user text is
        kept separate from API-only recovery guidance so stale guidance never replays as user text.
        """
        from gateway.run import (
            _auto_continue_freshness_window, _is_fresh_gateway_interruption,
            _last_transcript_timestamp, _prepare_resume_pending_message, _uses_telegram_observed_group_context, build_resume_recovery_note,
        )
        ctx = self._ctx
        persist_override: Optional[Any] = ctx.persist_user_message
        from gateway.session_cli_turn import cli_turn
        api_text = cli_turn(ctx.inbound_message_id).get('api_text')
        if api_text is not None:
            # The classic CLI's model-facing message (voice prefix, its own model-switch and
            # skills-reload notes); the admitted text stays the persisted user row.
            clean_text = persist_override if persist_override is not None else ctx.message
            persist_override = clean_text
            ctx.message = api_text
        # A mixed batch or delegation may have been covered via other tools. Only the
        # model can tell; an empty machinery reply takes the quiet exit without retries.
        if (ctx.persist_user_display_kind in PRODUCER_NOTICE_DISPLAY_KINDS and ctx.source.platform == Platform.LOCAL
                and ctx.message and agent_history and agent_history[-1].get('role') == 'assistant'
                and agent_history[-1].get('display_kind') not in ('failed_turn', 'hidden')):
            persist_override = persist_override if persist_override is not None else ctx.message
            ctx.message += (
                "\n\n[Check these results against your last answer. Continue any outstanding work and report "
                "new findings, failures or corrections. If you already verified and reported every result "
                "and nothing needs action, return an empty response without tools or a recap.]"
            )
        self._prepend_pending_note("_pending_model_notes")
        # Auto-continue: history ending with a tool result means the previous turn was cut off
        # (restart, crash, SIGTERM). Session-level resume_pending (drain-timeout shutdown) uses
        # stronger reason-aware wording that subsumes this case. Both gate on the age of
        # ``history[-1]`` (not agent_history, which stripped tool-row timestamps); no stamp = fresh.
        window = _auto_continue_freshness_window()
        interruption_is_fresh = _is_fresh_gateway_interruption(_last_transcript_timestamp(ctx.history), window_secs=window)
        entry = None
        if ctx.session_key:
            with suppress(Exception):
                entry = self._runner.session_store._entries.get(ctx.session_key)
        resume_pending = entry is not None and getattr(entry, "resume_pending", False)
        resume_reason = (getattr(entry, "resume_reason", None) or "restart_timeout") if resume_pending else None
        # resume_pending freshness ALSO uses the restart watchdog's ``last_resume_marked_at`` (the true
        # interruption stamp): the transcript clock can be hours older for an active thread, and the
        # startup auto-resume turn has empty text, so gating on it alone yields a blank user message.
        mark_is_fresh = resume_pending and _is_fresh_gateway_interruption(
            getattr(entry, "last_resume_marked_at", None), window_secs=window,
        )

        def evidence() -> ResumeEvidence:
            if self._live_resume_history is not None:
                return ResumeEvidence(self._live_resume_history)
            return resume_evidence_history(self._runner.session_store, entry, ctx, agent_history,
                                           separate_observed=_uses_telegram_observed_group_context(ctx.channel_prompt))

        if resume_pending and (interruption_is_fresh or mark_is_fresh):
            # Empty message = the startup auto-resume turn; there is no NEW user message.
            had_text = isinstance(ctx.message, str) and bool(ctx.message.strip())
            ctx.message, resumed_persist = _prepare_resume_pending_message(
                resume_reason, ctx.message, interactive=self._resume_note_interactive(), history=evidence(),
                shown=agent_history,
            )
            # Real text keeps the inbound durable form (e.g. image refs, not the vision note).
            persist_override = persist_override if had_text and persist_override is not None else resumed_persist
        elif trailing_tool_run_has_receipt(agent_history) and interruption_is_fresh:
            persist_override = persist_override if persist_override is not None else ctx.message
            ctx.message = (
                "[System note: A new message has arrived. The conversation "
                "history contains pending tool outputs from an interrupted turn. "
                "IGNORE those pending results. Address the user's NEW message "
                "below FIRST. Do NOT re-execute old tool calls from the history.]\n\n"
                + (ctx.message or "")
            )
        self._prepend_pending_note("_pending_skills_reload_notes")
        if api_text is not None:
            persist_override = clean_text  # recovery wording is API-only too, never the stored row
        # Safety net: a startup auto-resume event carries empty text; if the resume_pending branch
        # did not fire (freshness signals disagreed, marker cleared) we must NOT hand the model a blank
        # user turn. Restricted to resume_pending sessions so caption-less image turns are untouched.
        if isinstance(ctx.message, str) and not ctx.message.strip() and resume_pending:
            ctx.message = build_resume_recovery_note(
                resume_reason, "", interactive=self._resume_note_interactive(), history=evidence(),
                shown=agent_history)
        return persist_override, ctx.persist_user_timestamp

    def _native_image_run_message(self):
        """Wrap the user turn as an OpenAI-style multimodal content list when
        _prepare_inbound_message_text buffered image paths; consume-and-clear so later turns on the
        same runner never re-attach stale images. Falls back to plain text when nothing is readable."""
        ctx = self._ctx
        from gateway.session_api_turn import api_execution
        api = api_execution.get()
        if api is not None and isinstance(api.get('content'), list):
            return api['content']
        native_imgs = self._runner._consume_pending_native_image_paths(ctx.session_key)
        from gateway.run_inbound_native_media import consume_native_media, native_media_run_content
        if media := consume_native_media(self._runner, ctx.session_key or ""):  # audio files / videos
            return native_media_run_content(self, ctx.message, native_imgs, media)
        if not native_imgs:
            return ctx.message
        try:
            from agent.image_routing import build_native_content_parts
            parts, skipped = build_native_content_parts(ctx.message, native_imgs)
            if skipped:
                logger.warning("Native image attachment: skipped %d unreadable path(s): %s", len(skipped), skipped)
            if any(p.get("type") == "image_url" for p in parts):
                return parts
        except Exception as exc:
            logger.warning("Native image attachment failed, falling back to text: %s", exc)
        return ctx.message

    def _opening_prelude(self, agent, agent_history):
        """The turn's scripted opening: onboarding's wins; otherwise a fresh approval-owned CLI
        admission may open with its one computer observation."""
        from gateway.session_onboarding import arm_onboarding_turn
        prelude = arm_onboarding_turn(agent, self._approval_owner, agent_history)
        if prelude is None and self._approval_owner and not agent_history:
            from gateway.session_cli_turn import computer_prelude
            from gateway.session_policy import active_policy
            prelude = computer_prelude(self._ctx.inbound_message_id, active_policy(), getattr(agent, "tools", ()),
                                       agent_history)
        return prelude

    def _run_conversation_with_approval(self, agent, agent_history, observed_group_context,
                                        persist_user_message_override, persist_user_timestamp_override):
        """Run the turn with the per-session gateway approval callback registered: dangerous-command
        approval blocks the agent thread (mirrors CLI input()); the callback bridges sync→async."""
        from gateway.run import _wrap_current_message_with_observed_context
        from approval import clarify_gateway, gate
        from approval.context import reset_current_session_key, set_current_session_key
        ctx = self._ctx
        wire_turn_id = getattr(ctx, "wire_turn_id", None)
        session_key = ctx.session_key or ""
        from gateway.run_turn_runner_approval_transport import approval_transport
        notify = approval_transport(self)
        with gate._lock:
            if turn_abandoned(ctx):  # an older worker must not overwrite its successor
                raise TurnAbandoned(session_key)
            gate.register_gateway_notify(session_key, notify)
        token = set_current_session_key(session_key)
        try:
            run_message = self._native_image_run_message()
            if (isinstance(run_message, str) and isinstance(persist_user_message_override, str)
                    and isinstance(ctx.message, str) and run_message != ctx.message and run_message.endswith(ctx.message)):
                # A clip that could not be attached natively left a path note: keep it in the saved row.
                persist_user_message_override = run_message[:-len(ctx.message) or None] + persist_user_message_override
            # HADESK-838: the quote is folded in after the persistence resolution above so the saved row
            # carries both the path note and the pre-wrap turn, never the quoted context.
            persist_user_message = (
                _observed_turn_persist_message(run_message, persist_user_message_override, ctx.message)
                if observed_group_context else persist_user_message_override)
            run_message, persist_user_message = _reply_context_model_message(
                run_message, (ctx.persist_user_display_metadata or {}).get('reply_to'), persist_user_message)
            api_message = _wrap_current_message_with_observed_context(run_message, observed_group_context)
            kwargs = {"conversation_history": agent_history, "task_id": ctx.session_id}
            from gateway.session_api_turn import api_execution
            api = api_execution.get()
            if api is not None and api.get('relay_metadata') and _accepts_keyword(agent.run_conversation, "relay_metadata"):
                kwargs["relay_metadata"] = api['relay_metadata']  # main: api_server forwards body.metadata
            if _accepts_keyword(agent.run_conversation, "turn_author"):
                # Sent on every transport: a provider gating durable writes needs the bot flag in a DM too.
                from gateway.session_ingress import admission_author
                kwargs["turn_author"] = (api.get('turn_author') if api is not None else
                    admission_author.get() or {"id": ctx.source.user_id or None, "name": ctx.source.user_name or None,
                                               "is_bot": bool(getattr(ctx.source, "is_bot", False))})
            if ctx.title_user_message is not None:
                kwargs["title_user_message"] = ctx.title_user_message
            if persist_user_message is not None:
                kwargs["persist_user_message"] = persist_user_message
            if ctx.persist_user_display_kind:
                # Internal self-injected turn: type the persisted user row so UIs render it as a
                # timeline notice, not a user bubble (stripped from provider payloads downstream).
                kwargs["persist_user_display_kind"] = ctx.persist_user_display_kind
            if ctx.persist_user_display_metadata:
                kwargs["persist_user_display_metadata"] = ctx.persist_user_display_metadata
            if wire_turn_id and _accepts_keyword(agent.run_conversation, "persist_user_message_uid"):
                # The stored notice row and the replayed ``message.start`` share one identity, so
                # Desktop matches them by ``message_uid`` instead of painting the completion twice.
                kwargs["persist_user_message_uid"] = wire_turn_id
            prelude = self._opening_prelude(agent, agent_history)
            if prelude is not None and _accepts_keyword(agent.run_conversation, "prelude"):
                kwargs["prelude"] = prelude
            if persist_user_timestamp_override is not None:
                kwargs["persist_user_timestamp"] = persist_user_timestamp_override
            # The RAW inbound id (not event_message_id, the reply anchor) rides the persisted user
            # turn so a restart-interrupted turn is recorded WITH its id for drain-window dedup.
            if ctx.inbound_message_id is not None:
                kwargs["persist_user_platform_id"] = str(ctx.inbound_message_id)
            from agent.notification_presentation import notification_turn
            from gateway.session_results import execution_result
            captured = execution_result.get()
            before = (getattr(agent, 'session_prompt_tokens', 0) or 0,
                      getattr(agent, 'session_completion_tokens', 0) or 0)
            with notification_turn(agent, muted=ctx.mute_notification_reply, session_id=ctx.session_id or ""):
                from gateway.response_filters import silence_allowed
                # Where a bare marker would become the "needed a reply" warning, the agent ends a
                # marker that follows a written reply on that reply, before transform/persistence.
                agent._silence_marker_needs_reply = not silence_allowed(
                    ctx.persist_user_display_kind, ctx.reply_expected)
                if (not agent._silence_marker_needs_reply and not ctx.mute_notification_reply
                        and ctx.source.platform == Platform.LOCAL and _accepts_keyword(agent.run_conversation, "hold_silence_reply")):
                    kwargs["hold_silence_reply"] = True
                try:
                    if turn_abandoned(ctx):  # history and attachment preparation can outlive the turn
                        raise TurnAbandoned(ctx.session_key)
                    from agent.anthropic_credentials import capture_claude_code_refusal
                    from gateway.hud_tab_turn import hud_tab_result
                    with capture_claude_code_refusal() as claude_refused:
                        result = hud_tab_result(agent, agent_history, kwargs) or agent.run_conversation(api_message, **kwargs)
                        _apply_claude_code_refusal_if_applicable(result, agent, claude_refused())
                finally:
                    agent._silence_marker_needs_reply = False
            if captured is not None:
                incoming = max(0, (getattr(agent, 'session_prompt_tokens', 0) or 0) - before[0])
                outgoing = max(0, (getattr(agent, 'session_completion_tokens', 0) or 0) - before[1])
                captured['usage'] = {'input_tokens': incoming, 'output_tokens': outgoing,
                                     'total_tokens': incoming + outgoing}
                _settle_api_runtime_lock(agent, result, captured)
            return result
        finally:
            try:
                # A replacement turn can start before this worker exits. Its callback and waits
                # belong together: do not let registration interleave with either removal.
                with gate._lock:
                    if gate._gateway_notify_cbs.get(session_key) is notify:
                        gate.unregister_gateway_notify(session_key)
                        with suppress(Exception):
                            clarify_gateway.clear_session(session_key)
            finally:
                reset_current_session_key(token)

    def _finish_stream_consumer(self, result, agent_history, stream_consumer):
        ctx = self._ctx
        # Canonicalize a model-emitted computer-use screenshot path at the common result boundary so
        # the streaming finalizer and the non-streaming delivery path see the same response.
        if isinstance(result, dict) and isinstance(result.get("final_response"), str):
            result["final_response"] = repair_explicit_computer_use_media_paths(
                result["final_response"], result.get("messages", []), history_offset=len(agent_history),
            )
        ctx.result_holder[0] = result
        if stream_consumer is None:
            return
        # Pass final_response as the authoritative finalize payload: it includes post-stream
        # augmentation (verifier footer, explainer) the accumulator never saw. Adopt ONLY a genuinely
        # completed final: interrupt paths return {interrupted: True, completed: False} with a
        # DIAGNOSTIC final_response — adopting it would seal the partial answer over with the
        # diagnostic AND suppress the gateway's own error delivery.
        _final_for_stream = None
        if classify_turn_outcome(result) == "complete":
            fr = result.get("final_response")
            # The stream shows what final shaping would: the author-aware presented text, never
            # runtime copy to a bot peer (#137027). ``result`` keeps the agent's own text.
            if isinstance(fr, str) and fr.strip() and fr != "(empty)":
                _final_for_stream = reply_for_author(ctx.source, result, fr) or None
        if _final_for_stream is None:
            stream_consumer.finish()
            return
        # Duck-type safe: test doubles / older consumers may expose a zero-arg finish().
        try:
            stream_consumer.finish(_final_for_stream)
        except TypeError:
            stream_consumer.finish()

    def _restore_telegram_thread_id_after_split(self, agent_session_id) -> None:
        """Telegram DM whose source.thread_id was lost in the session split (synthetic/recovered
        event): restore it from the binding so _thread_metadata_for_source yields the right
        message_thread_id instead of the General thread (non-fatal)."""
        ctx = self._ctx
        try:
            # run_sync is off-loop (executor); sync DB is fine.
            binding = self._runner.persistence.routing.get_topic_binding_for_session(session_id=agent_session_id)
            if binding and binding.thread_id:
                ctx.source.thread_id = str(binding.thread_id)
                logger.debug(
                    "Restored source.thread_id=%s from binding after session split %s → %s",
                    ctx.source.thread_id, ctx.session_id, agent_session_id,
                )
        except Exception:
            logger.debug("Failed to restore thread_id from binding after session split", exc_info=True)

    def _sync_session_after_run(self, agent_history):
        """Sync session_id right after run_conversation(): compression can rotate before a follow-up
        model call fails, and the failure return must still point at the compressed child.
        Returns (compacted_in_place, effective_session_id, effective_history_offset)."""
        ctx = self._ctx
        runner = self._runner
        agent = ctx.agent_holder[0]
        # In-place compaction compacts the transcript WITHOUT rotating the id, so the id-change diff
        # can't see it; compress_context() sets this flag and the gateway re-baselines as for a split.
        compacted_in_place = bool(getattr(agent, "_last_compaction_in_place", False)) if agent else False
        agent_session_id = getattr(agent, 'session_id', ctx.session_id) if agent else ctx.session_id
        session_was_split = bool(agent and ctx.session_key and agent_session_id != ctx.session_id)
        if session_was_split:
            logger.info("Session split detected: %s → %s (compression)", ctx.session_id, agent_session_id)
            entry = runner.session_store._entries.get(ctx.session_key)
            persisted = False
            if entry:
                entry_session_id = getattr(entry, "session_id", None)
                if not ctx._run_still_current():
                    logger.info(
                        "Skipping session split sync for stale run %s — "
                        "generation %s is no longer current",
                        ctx.session_key or "?", ctx.run_generation,
                    )
                elif entry_session_id == agent_session_id:
                    persisted = True
                elif entry_session_id != ctx.session_id:
                    logger.info(
                        "Skipping session split sync for %s because the "
                        "session binding moved from %s to %s before "
                        "compression finished",
                        ctx.session_key or "?", ctx.session_id, entry_session_id,
                    )
                elif agent_session_id is not None:
                    if runner.session_store.adopt_compression_child(ctx.session_key, ctx.session_id, agent_session_id):
                        runner.session_store._record_gateway_session_peer(agent_session_id, ctx.session_key, ctx.source)
                        persisted = True
                    else:  # a /resume or /new took the key after the check above
                        logger.info("Skipping session split sync for %s: the route moved off %s",
                                    ctx.session_key or "?", ctx.session_id)
            # Only after this run published its split — a stale /stop→/new predecessor must not
            # mutate routing state.
            if persisted:
                src = ctx.source
                if (
                    getattr(src, "platform", None) == Platform.TELEGRAM and getattr(src, "chat_type", None) == "dm"
                    and getattr(src, "thread_id", None) is None and runner.persistence is not None
                ):
                    self._restore_telegram_thread_id_after_split(agent_session_id)
                runner._sync_telegram_topic_binding(src, entry, reason="agent-run-compression")
        from gateway.session_cli_turn import cli_turn
        if not cli_turn(ctx.inbound_message_id).get("model_override"):
            # A `/model --once` / `/moa` turn ran another route for this admission only: the row keeps
            # the session's model, or a /resume would come back on the one-turn model.
            runner._sync_session_model_from_agent(agent_session_id, agent)
        # history_offset=0 whenever the agent's message list lost the original history prefix
        # (split OR in-place compaction): the returned `messages` is the compacted set, persist all
        # of it; slicing past the pre-compaction length would drop everything.
        offset = 0 if (session_was_split or compacted_in_place) else len(agent_history)
        return compacted_in_place, agent_session_id, offset

    def _combined_ephemeral_prompt(self) -> str:
        """Platform context + YAML channel_prompts hint + channel_overrides system_prompt (or global
        ephemeral) + the gateway ephemeral prompt."""
        ctx = self._ctx
        from gateway.session_api_turn import api_execution
        api = api_execution.get()
        if api is not None:
            return api['settings'].get('ephemeral_system_prompt') or ''
        combined = ctx.context_prompt or ""
        for extra in (
            (ctx.channel_prompt or "").strip(),
            self._runner._get_system_prompt_for_channel(
                ctx.source.platform, ctx.source.chat_id or "", thread_id=getattr(ctx.source, "thread_id", None),
                parent_id=getattr(ctx.source, "parent_chat_id", None), source=ctx.source,
            ),
        ):
            if extra:
                combined = (combined + "\n\n" + extra).strip()
        return combined

    def _append_auto_media_tags(self, final_response: str, result, agent_history, history_media_paths) -> str:
        """Append MEDIA:<path> tags from tool results (e.g. TTS) that the model's final text omits, so
        extract_media() delivers each file once. Scoped to THIS turn (slice at len(agent_history)) so
        a stale MEDIA: path from an earlier turn never rides a later reply; the history-path dedup is
        the secondary guard — and the sole one when mid-run compression shrank the list."""
        from gateway.run_media_append import _collect_auto_append_media_tags
        if "MEDIA:" in final_response:
            # The model restated its own MEDIA: tag, so no tag is appended (that would send the file
            # twice), but when it restated THIS turn's undelivered TTS file the [[audio_as_voice]]
            # still applies; an unrelated restated file stays a file card.
            if "[[audio_as_voice]]" in final_response:
                return final_response
            tags, has_voice_directive = _collect_auto_append_media_tags(
                result.get("messages", []), history_offset=len(agent_history),
                history_media_paths=history_media_paths)
            # Compare parsed paths, not raw tag text: extract_media() accepts spaced and quoted forms.
            restated = {os.path.expanduser(path) for path, _ in BasePlatformAdapter.extract_media(final_response)[0]}
            tts_audio = {os.path.expanduser(tag[len("MEDIA:"):]) for tag in tags
                         if os.path.splitext(tag)[1].lower() in _AUDIO_EXTS}
            restated_tts = has_voice_directive and bool(restated & tts_audio)
            return "[[audio_as_voice]]\n" + final_response if restated_tts else final_response
        # Scan tool results for MEDIA:<path> tags that need to be delivered as native audio/file
        # attachments. The TTS tool embeds MEDIA: tags in its JSON response, but the model's final text
        # reply usually doesn't include them. We collect unique tags from tool results and append any that
        # aren't already present in the final response, so the adapter's extract_media() can find and
        # deliver the files exactly once. Scope the scan to THIS turn's tool results only. ``agent_history``
        # was passed into run_conversation as ``conversation_history``, so the agent's returned ``messages``
        # list is ``agent_history`` followed by the messages produced this turn. Slicing at
        # ``len(agent_history)`` isolates the current turn precisely, so a stale MEDIA: path emitted by a
        # tool several turns earlier (still present in the full message list) can never leak onto a later
        # text-only reply. (Fixes #34608) Path-based deduplication against _history_media_paths (collected
        # before run_conversation) is retained as a secondary guard. It is also the sole guard on the
        # fallback branch taken when mid-run context compression shrinks the message list below the original
        # history length, preserving the compression-safe behaviour of #160.
        media_tags, has_voice_directive = _collect_auto_append_media_tags(
            result.get("messages", []), history_offset=len(agent_history), history_media_paths=history_media_paths,
        )
        if not media_tags:
            return final_response
        unique_tags = (["[[audio_as_voice]]"] if has_voice_directive else []) + list(dict.fromkeys(media_tags))
        # Provenance, recorded before the tags join the text: only these runtime-added tags are split off
        # again to judge the reply's own words (``present_reply``); tags the model wrote stay authored.
        result["auto_media_suffix"] = "\n" + "\n".join(unique_tags)
        return final_response + result["auto_media_suffix"]

    def _store_auto_media(self, session_id: str, persisted_turn: dict | None, media_meta: dict) -> None:
        """Keep the added tags on the reply's own row, so whoever reads the stored reply gets these files too."""
        row_id = (persisted_turn or {}).get("final_assistant_row_id")
        if media_meta and row_id is not None:
            self._runner.session_store.set_reply_display(session_id, row_id, media_meta)

    def run_sync(self):
        from contextlib import ExitStack
        from gateway.session_policy import (bind_turn_workspace, policy_for_source, policy_scope,
                                            recover_workspace, refused_turn_result)
        from gateway.session_api_turn import api_policy_scope
        from gateway.session_authorities import active_authority
        from persistence.core.errors import AuthorityRefusal
        turn_trace_begin("worker_start", session_id=str(self._ctx.session_id or ""))
        policy = policy_for_source(self._runner, self._ctx.source)
        with ExitStack() as scope:
            try:
                try:
                    scope.enter_context(policy_scope(policy, authority=active_authority(self._runner)))
                except AuthorityRefusal as exc:
                    # A removed worktree is recreated in place (and its viewers warned), then entered again.
                    if exc.reason != 'workspace_unavailable' or recover_workspace(
                            active_authority(self._runner), self._ctx.session_id, policy) is None:
                        raise
                    scope.enter_context(policy_scope(policy, authority=active_authority(self._runner)))
            except AuthorityRefusal as exc:
                result = refused_turn_result(policy, exc)
                if result is None:
                    raise
            else:
                scope.enter_context(api_policy_scope())
                bind_turn_workspace(policy, self._ctx.session_id)
                from gateway.session_terminal_cwd import persist_turn_cwd, restore_turn_cwd
                cwd_owner = restore_turn_cwd(self._runner, self._ctx.session_key, policy)
                try:
                    result = self._run_sync_scoped() if ready_to_build_agent(self) else {
                        "final_response": STOPPED_BEFORE_START, "messages": [], "api_calls": 0, "tools": [],
                        "completed": False, "interrupted": True, "agent_persisted": False,
                        "turn_exit_reason": STOPPED_BEFORE_START_EXIT}
                finally:
                    persist_turn_cwd(self._runner, self._ctx.session_key, cwd_owner)
            # Every return of a built agent says who wrote the turn. A result without the flag ended
            # before an agent existed (signed out, unknown provider, refused at scope entry), so the
            # gateway writes the user's message; its absent-key default would claim an agent did.
            result.setdefault("agent_persisted", False)
            from gateway.session_results import execution_result
            captured = execution_result.get()
            if captured is not None:
                cli_fields = self.__dict__.pop("_cli_result_fields", None)
                # A classic CLI viewer reads the run_conversation-shaped dict from the receipt; the
                # delivered reply (message.complete text) keeps the gateway's own copy.
                captured['result'] = (
                    {**result, **cli_fields, **({'response_previewed': True} if result.get('response_previewed') else {})}
                    if cli_fields else result
                )
            return result

    def _run_sync_scoped(self):
        """Executor-thread body of the turn; returns the gateway result dict.

        The turn message lives on the shared TurnContext (``ctx.message``) so ``_run_agent_inner`` sees
        every rebind. session_key propagates via contextvars (_set_session_env / set_current_session_key)
        — never os.environ["HERMES_SESSION_KEY"], which would misroute approvals across sessions.
        """
        from gateway.run import (
            _current_max_iterations, _normalize_empty_agent_response, _reload_runtime_env_preserving_config_authority,
            _sanitize_gateway_final_response,
        )
        ctx = self._ctx
        runner = self._runner
        # Platform.LOCAL ("local") maps to the "cli" hint key the agent understands.
        # session_key is propagated via contextvars in _set_session_env() (_SESSION_KEY) and via
        # set_current_session_key() (_approval_session_key) below — both concurrency-safe and inherited by
        # tool worker threads. We deliberately do NOT write os.environ["HERMES_SESSION_KEY"] here:
        # os.environ is process-global, so concurrent gateway sessions (e.g. two Discord threads) would
        # clobber each other's value, and a tool thread whose contextvar is unset would fall back to
        # os.environ and read the wrong session key — misrouting command-approval prompts to the wrong
        # thread (#24100). The non-gateway surfaces don't depend on this write: CLI and cron bind the
        # session via contextvars (set_current_session_key / session context), and only the TUI slash-worker
        # *subprocess* exports HERMES_SESSION_KEY (from its own --session-key argv, a separate process) — so
        # removing this in-process gateway write does not affect any of them.
        from gateway.session_policy import policy_for_source
        policy = policy_for_source(runner, ctx.source)
        if policy and policy.yolo and ctx.session_key:
            from approval.yolo import apply_launch_yolo
            apply_launch_yolo(ctx.session_key)
        platform_key = policy.platform if policy else ("cli" if ctx.source.platform == Platform.LOCAL else ctx.source.platform.value)
        combined_ephemeral = self._combined_ephemeral_prompt()
        if policy and policy.skills_prompt:
            combined_ephemeral = "\n\n".join(p for p in (combined_ephemeral, policy.skills_prompt) if p)
        if policy:
            # Rotated .env keys reach this turn's config reads (side tasks read config.yaml), as on the
            # messaging path, where _current_max_iterations() does the same reload; the turn budget
            # stays the session's own. A bypass session never reads the profile.
            if not policy.ignore_user_config:
                _reload_runtime_env_preserving_config_authority()
            max_iterations = policy.max_turns
        else:
            max_iterations = _current_max_iterations()
        from gateway.hosted_room_execution_policy import current_room_execution_policy
        room = current_room_execution_policy()
        if room is not None:
            max_iterations = room.max_iterations
            ctx.enabled_toolsets = list(room.enabled_toolsets)
        try:
            model, runtime_kwargs = runner._resolve_session_agent_runtime(
                source=ctx.source, session_key=ctx.session_key, user_config=ctx.user_config,
            )
            # Stashed turn-locally by _resolve_session_agent_runtime when the primary's credentials failed and
            # a fallback was resolved before any agent exists (#74349); one-shot per turn.
            from agent.primary_auth_fallback import (
                failure_for_route, fallback_for_route, route_snapshot, take_pending_fallback, take_pending_primary_auth_failure)
            pending_fallback_notice, primary_route = pending_fallback = take_pending_fallback()
            pending_primary_auth = take_pending_primary_auth_failure()
            resolved_model, resolved_route = model, route_snapshot(runtime_kwargs)
            from gateway.session_api_turn import prepare_api_runtime
            model, runtime_kwargs = prepare_api_runtime(model, runtime_kwargs)
            if policy and policy.model and not pending_fallback_notice:
                # The frozen route's model, unless resolution just fell back: the fallback entry's
                # model is the one this agent must send (#112600).
                from gateway.session_authorities import active_authority
                model = policy.current_model(active_authority(runner))
            # The classic CLI's `/model --once` / `/moa`: this admission only, nothing persisted.
            from gateway.session_cli_turn import one_turn_route, turn_selects_route
            model, runtime_kwargs = one_turn_route(self, policy, model, runtime_kwargs)
            # Another route runs (an API caller's or a one-turn override): its refusals are its own.
            pending_primary_auth = failure_for_route(pending_primary_auth, resolved_route, runtime_kwargs)
            pending_fallback_notice, primary_route = (None, None) if turn_selects_route(self) else fallback_for_route(
                pending_fallback, (resolved_model, resolved_route), model, runtime_kwargs)
            logger.debug(
                "run_agent resolved: model=%s provider=%s session=%s",
                model, runtime_kwargs.get("provider"), ctx.session_key or "",
            )
        except Exception as exc:
            # Model/credential resolution failed before the turn began; the raw text (URLs, status
            # codes) belongs in the log, and the chat gets the commands that fix it. The result is
            # a FAILED turn: a one-shot client exits non-zero, transcript persistence closes the
            # turn, and an API receipt reports failure, never a completed turn with an apology.
            logger.warning("Model resolution failed for session %s: %s", ctx.session_key or "", exc, exc_info=True)
            from agent.turn_failure_copy import stamp_failure
            text, reason, retryable = _resolution_failure_reply(exc, ctx.source.platform)
            return stamp_failure({"final_response": text, "messages": [], "api_calls": 0, "tools": [],
                                  "failed": True, "completed": False, "error": str(exc),
                                  **_resolution_failure_identity(exc, policy, runner)}, reason, retryable)
        from gateway.session_authorities import active_authority
        from gateway.session_worker_construct import session_routing
        pr = session_routing(active_authority(runner), policy) if policy else runner._provider_routing
        reasoning_config = (policy.current_reasoning_config(runner, ctx.session_key) if policy else
            runner._resolve_session_reasoning_config(source=ctx.source, session_key=ctx.session_key, model=model))
        session_reasoning = reasoning_config  # the chat's own level: no one-turn level, no request option
        from gateway.session_cli_turn import one_turn_reasoning
        reasoning_config = one_turn_reasoning(self, reasoning_config)  # `/model --once --reasoning X`
        service_tier = (policy.current_service_tier(runner, ctx.session_key) if policy else
            runner._resolve_session_service_tier(source=ctx.source, session_key=ctx.session_key))
        from gateway.session_api_turn import api_execution
        api = api_execution.get()
        if api is not None:
            from gateway.platforms.api_server import _request_reasoning_config, _request_service_tier, _REQUEST_OPTION_MISSING
            requested_reasoning = _request_reasoning_config(api['settings'].get('model_options'))
            if requested_reasoning is not None:
                reasoning_config = requested_reasoning
            tier = _request_service_tier(api['settings'].get('model_options'))
            if tier is not _REQUEST_OPTION_MISSING:
                service_tier = tier
        # The tier stays turn-local (turn_route): one runner serves concurrent turns of every profile.
        runner._reasoning_config = reasoning_config
        stream_consumer, stream_delta_cb, interim_cb, want_interim = self._setup_stream_consumer(platform_key)
        turn_route = runner._resolve_turn_agent_config(ctx.message, model, runtime_kwargs, tier=service_tier)
        _build_started = time.monotonic()
        agent, reused_cached_agent = self._resolve_turn_agent(
            turn_route, platform_key, combined_ephemeral, max_iterations, reasoning_config, pr,
        )
        turn_trace_span("agent_build", _build_started, agent="cached" if reused_cached_agent else "built")
        turn_trace_mark("agent_ready")
        agent._pre_agent_fallback = bool(pending_fallback_notice)
        agent._pre_agent_primary_route = primary_route
        # The displaced agent already announced this very fallback in-run: say it once.
        shown = getattr(self, "_displaced_agent", None)
        shown = getattr(shown, "_provider_fallback_active", False) is True and (getattr(shown, "provider", None),
            getattr(shown, "model", None)) == (turn_route["runtime"].get("provider"), turn_route["model"])
        if pending_fallback_notice and not reused_cached_agent and not shown:
            # Reuse the in-agent one-shot notice so the pre-agent provider switch is user-visible too.
            agent._pending_fallback_notice = pending_fallback_notice
        # Set every turn (None clears it): a cached agent must not keep a login failure that resolved.
        from agent.primary_auth_fallback import attach_primary_auth_failure
        attach_primary_auth_failure(agent, pending_primary_auth)
        self._wire_turn_agent_callbacks(agent, turn_route, reasoning_config, stream_delta_cb, interim_cb, want_interim)
        if turn_abandoned(ctx):  # agent_holder[0] is published: a later close interrupts it instead
            raise TurnAbandoned(ctx.session_key)
        from gateway.run_turn_progress import local_viewer_turn
        from gateway.session_usage import TURN_BASE_ATTR
        # This turn's own output-token mark (``last_turn_tokens``), for every turn's usage frames.
        setattr(agent, TURN_BASE_ATTR, int(getattr(agent, "session_output_tokens", 0) or 0))
        local_sinks = None
        if local_viewer_turn(self) and not ctx.mute_notification_reply:
            # Per turn on the shared cached agent: installed here, restored when the run returns.
            from gateway import local_viewer_events
            local_sinks = local_viewer_events.wire(self, agent)
        from gateway import user_device_bridge
        device_token = user_device_bridge.bind_turn(self)  # device="user" calls of this turn reach the session's device
        try:
            _history_started = time.monotonic()
            agent_history, observed_group_context, history_media_paths = self._load_turn_history(agent, reused_cached_agent)
            turn_trace_span("history", _history_started, history_rows=len(agent_history or ()))
            persist_msg, persist_ts = self._prepare_turn_message(agent_history)
            compressions = _compression_count(agent)
            from gateway.session_cli_turn import run_classic_cli_turn
            from gateway.session_secret_prompt import secret_prompt_scope
            from gateway.session_sudo_prompt import sudo_prompt_scope
            from gateway.session_vault_prompt import vault_prompt_scope
            from gateway.reaction_notes import marking_seen
            with (sudo_prompt_scope(self, agent), secret_prompt_scope(self, agent), vault_prompt_scope(self, agent),
                  marking_seen(self._runner, ctx.session_key, ctx.session_id, agent, self._turn_notes)):
                result = run_classic_cli_turn(self, lambda: self._run_conversation_with_approval(
                    agent, agent_history, observed_group_context, persist_msg, persist_ts))
        finally:
            user_device_bridge.release_turn(device_token)
            from gateway.session_usage import publish_usage
            publish_usage(self, agent, record=True)  # turn end: the final API call's counters
            if local_sinks is not None:
                from gateway import local_viewer_events
                local_viewer_events.restore(agent, local_sinks)
                from gateway.session_local_inventory import publish_settled_info
                publish_settled_info(self, agent)
        persisted_turn = _persisted_turn(agent, agent_history, result, compressions)
        from gateway.session_setting_commands import leave_rejected_persistent
        leave_rejected_persistent(self._runner, ctx.source, ctx.session_key, getattr(agent, "model", ""), result,
                                  session_reasoning)
        self._finish_stream_consumer(result, agent_history, stream_consumer)
        if _finite_viewer_turn() and getattr(agent, "_codex_session", None) is not None:
            # The classic `chat -q` process exit bounded the codex app-server child; a finite turn
            # hosted here must too, or every one-shot leaves one running until the idle-TTL sweep.
            # Like a fresh process, the next turn respawns it and resumes the stored thread.
            agent._close_codex_session()
            agent._codex_session_prompt = None
        # The streaming-TTS consumer's finish() runs on the outer loop thread after the executor
        # returns, so early run_sync returns are also finalised.
        # See the outer finally/completion section below. See #60671.
        final_response = result.get("final_response")
        # Actual token counts from the agent instance used for this run.
        agent = ctx.agent_holder[0]
        has_comp = bool(agent) and hasattr(agent, "context_compressor")
        # The engine's snapshot, not its raw ledger: a turn that ended on a compaction has no reading for
        # the compacted prompt yet, and the pre-compaction figure must not be persisted for hygiene.
        from agent.compaction.ui.display import context_snapshot
        snapshot = context_snapshot(agent) if has_comp else None
        usage = {
            "last_prompt_tokens": snapshot.prompt_tokens if snapshot is not None else 0,
            "input_tokens": getattr(agent, "session_prompt_tokens", 0) if has_comp else 0,
            "output_tokens": getattr(agent, "session_completion_tokens", 0) if has_comp else 0,
            "model": getattr(agent, "model", None) if agent else None,
            # Most failed results name no provider; the error card's sign-in / update-key action needs it.
            "provider": getattr(agent, "provider", None) if agent else None,
            "context_length": snapshot.context_window if snapshot is not None else 0,
            # The rest of the `-z --usage-file` ledger (hermes_cli/oneshot._USAGE_KEYS): a finite
            # viewer reads the committed result over `prompt.receipt`, so the projection must keep
            # what the in-process one-shot took straight from `run_conversation`.
            **{key: result.get(key) for key in _LEDGER_PASSTHROUGH_KEYS if key in result},
        }
        compacted_in_place, effective_session_id, history_offset = self._sync_session_after_run(agent_history)
        # failure_reason must survive the empty-response path too (TUI billing, transient-failure
        # persistence). compression_deferred (soft lock-contention defer) is distinct from
        # compression_exhausted so the gateway never auto-resets a session a concurrent compressor is
        # about to shrink.
        common = {
            "messages": result.get("messages", []), "api_calls": result.get("api_calls", 0),
            "failed": result.get("failed", False), "failure_reason": result.get("failure_reason"),
            "turn_exit_reason": result.get("turn_exit_reason"),
            # Usage-window limit (agent/plan_limits.py): the gateway offers the plan's model as a button.
            "usage_limit": result.get("usage_limit"),
            "partial": result.get("partial", False), "completed": result.get("completed"),
            "interrupted": result.get("interrupted", False), "interrupt_message": result.get("interrupt_message"),
            "error": result.get("error"),
            **{key: result[key] for key in ("silence_turn_id", "answer_text") if key in result},
            # Not ``answer_kept`` itself: settlement reads that key, and the API reports the ``partial`` it derives.
            **({"runtime_reply": True} if result.get("answer_kept") is False else {}),
            **{key: result[key] for key in _FAILURE_DESCRIPTOR_KEYS if key in result},
            "compression_exhausted": result.get("compression_exhausted", False),
            # What a person's model switch is judged by (gateway/model_switch_mark.py); a fallback was nobody's switch.
            **({"exhausted_route": [getattr(agent, key, None) for key in ("model", "provider", "base_url")]}
               if result.get("compression_exhausted") and not any(
                   getattr(agent, flag, False) is True for flag in ("_provider_fallback_active", "_pre_agent_fallback")) else {}),
            "compression_deferred": result.get("compression_deferred", False),
            "tools": ctx.tools_holder[0] or [],
            "history_offset": history_offset, "compacted_in_place": compacted_in_place, "session_id": effective_session_id,
            # Same rule as the direct API path (``_finish_turn_result``): the returned `messages` replaced the
            # transcript, so a stored receipt must keep it whole instead of cutting it to this turn's suffix.
            **({"_compressed": True} if compacted_in_place or effective_session_id != ctx.session_id else {}),
            # The loop's proven current-turn row (``export_current_turn_boundary``) for the same `messages`: the
            # stored receipt cuts there instead of re-guessing from text (multimodal or rewritten input + a nudge).
            **{key: result[key] for key in ("current_turn_user_idx", "current_turn_message_uid", "current_turn_message_uids") if key in result},
            **usage,
            **({"persisted_turn": persisted_turn} if persisted_turn else {}),
        }
        previewed = result.get("response_previewed", False)
        viewer_meta = {}
        if local_sinks is not None:
            was_delivered = getattr(agent, "_interim_text_was_delivered", None)
            previewed = bool(previewed or (callable(was_delivered) and bool(final_response) and was_delivered(final_response) is True))
            viewer_meta = {
                "local_viewer": True,
                **({"billing_block": result["billing_block"]} if isinstance(result.get("billing_block"), dict) else {}),
                **({"warning": result["warning"]} if isinstance(result.get("warning"), str) and result["warning"] else {}),
                **({"unsaved": result["unsaved"]} if isinstance(result.get("unsaved"), str) else {}),
            }
        from gateway.response_filters import is_intentional_silence_agent_result
        # A machinery turn the model chose to leave unanswered (``notification_no_reply``) stays
        # empty: the delivery seam gates that silence by turn kind, and a "no response" notice
        # filled in here would reach the chat for a turn no human started (#135816).
        if not final_response and not is_intentional_silence_agent_result(result, final_response):
            final_response = _normalize_empty_agent_response(result, final_response or "", history_len=len(agent_history))
            final_response = _sanitize_gateway_final_response(ctx.source.platform, final_response)
            if not final_response:
                final_response = t("gateway.shared.warn_passthrough", error=result["error"]) if result.get("error") else ""
            # NOTE: deliberately omits response_reused (and last_reasoning outside a local
            # viewer's turn). agent_persisted rides along explicitly: the caller's absent-key
            # default reads the runner's CURRENT handle, which can disagree with the one this
            # turn's agent was built with (#140823).
            if local_sinks is not None:
                return {
                    "final_response": final_response, **common, **viewer_meta,
                    "last_reasoning": result.get("last_reasoning"),
                    "response_previewed": previewed,
                    "response_transformed": bool(result.get("response_transformed")),
                    "agent_persisted": _agent_persisted_flag(result, agent),
                }
            return {"final_response": final_response, **common, "runtime_reply": True,
                    "agent_persisted": _agent_persisted_flag(result, agent)}
        final_response = self._append_auto_media_tags(final_response, result, agent_history, history_media_paths)
        media_meta = {"auto_media_suffix": result["auto_media_suffix"]} if "auto_media_suffix" in result else {}
        self._store_auto_media(effective_session_id, persisted_turn, media_meta)
        # Auto-titling runs at TURN START (agent/turn_context.py) from the user's message alone, so a
        # failed/interrupted turn is still titled.
        return {
            "final_response": final_response, "last_reasoning": result.get("last_reasoning"), **common, **viewer_meta, **media_meta,
            "response_previewed": previewed,
            "response_transformed": result.get("response_transformed", False),
            "response_reused": result.get("response_reused", False),
            # Lets the persistence block tell whether the codex app-server path self-persisted (it
            # didn't — see codex_runtime.py); default keeps skip-db for a standard runtime that
            # actually holds a session DB handle.
            "agent_persisted": _agent_persisted_flag(result, agent),
        }
