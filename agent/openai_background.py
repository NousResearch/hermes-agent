"""Discounted HTTP Responses windows for a single scheduled cron execution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import logging

from agent.sdk_transform_bypass import bypass_sdk_request_transform
from agent.transports.codex import _is_public_openai_responses_origin
from agent.turn_liveness import resolve_turn_liveness_settings

logger = logging.getLogger(__name__)

# https://developers.openai.com/api/docs/guides/background#use-discounted-completion-windows
_MODELS = {"gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"}
# Allow for submission and polling around OpenAI's target. GETs aren't progress.
_WINDOW_MARGIN_S = 10 * 60


def _eligible(agent, model) -> bool:
    return (agent.api_mode == "codex_responses" and _is_public_openai_responses_origin(agent.base_url)
            and model in _MODELS)


@dataclass
class BackgroundRun:
    window: str
    continuation_id: str
    applied: bool = False
    warned: bool = False
    idle_default_s: float | None = None
    waiting: bool = False

    def bind(self, agent, config):
        """Set both idle defaults before the worker starts, only for this scheduled agent."""
        from agent.model_metadata import strip_codex_context_variant_suffix  # health: allow PLC0415 -- same lazy import as the Responses transport

        agent._cron_background = self
        model = (agent.request_overrides or {}).get("model", agent.model)
        if _eligible(agent, strip_codex_context_variant_suffix(model)):
            self.idle_default_s = {"2h": 2, "8h": 8}[self.window] * 3600 + _WINDOW_MARGIN_S
            # Cron's effective profile includes managed settings but not schema defaults.
            # The merged config would make an explicit 600 indistinguishable from omission.
            agent._turn_liveness_settings = resolve_turn_liveness_settings(config, default_timeout_s=self.idle_default_s)

    def submit(self, agent, request):
        from agent.chat_completion_helpers import _RequestClientRegistry  # health: allow PLC0415 -- keep the agent stack out of scheduler startup

        if agent._interrupt_requested:
            raise InterruptedError("Interrupted before background request")
        # The pinned SDK doesn't yet take background_options as a named argument.
        extra = dict(request.get("extra_body") or {})
        extra.update(background_options={"completion_window": self.window, "continuation_id": self.continuation_id},
                     service_tier="default", stream=False, background=True, store=False)
        kwargs = bypass_sdk_request_transform({**request, "stream": False, "extra_body": extra})
        clients = _RequestClientRegistry(agent)
        client = clients.set_client(agent._create_request_openai_client(reason="cron_background", api_kwargs=request))
        abort = clients.close_once
        agent._active_request_abort = abort
        reason = "request_error_cleanup"
        try:
            # Bound each HTTP exchange, not the queue wait. The cron watchdog owns
            # inactivity: don't let the inline stream timer truncate a multi-hour wait.
            kwargs.setdefault("timeout", 60.0)
            response = client.responses.create(**kwargs)
            self.applied = True
            self.waiting = True
            final = _poll(agent, client.responses, response, abort)
            reason = "request_complete"
            return final
        finally:
            self.waiting = False
            if agent._active_request_abort is abort:
                agent._active_request_abort = None
            clients.close_once(reason)


def _poll(agent, responses, response, abort):
    delay = 1
    response_id = response.id
    try:
        while response.status in ("queued", "in_progress"):
            # Only an outstanding HTTP exchange needs a cross-thread socket abort.
            agent._active_request_abort = None
            agent._hard_interrupt_requested.wait(delay)
            agent._active_request_abort = abort
            if agent._interrupt_requested:
                raise InterruptedError("Interrupted waiting for OpenAI background response")
            response = responses.retrieve(response_id, timeout=30.0)
            delay = min(delay * 2, 30)
        if agent._interrupt_requested:
            raise InterruptedError("Interrupted during OpenAI background request")
        return response  # Normal Responses validation, tool handling and accounting.
    except Exception:
        agent._active_request_abort = None
        try:
            responses.cancel(response_id, timeout=5.0)
        except Exception:
            logger.warning("Could not cancel OpenAI background response")
        if agent._interrupt_requested:
            raise InterruptedError("Interrupted waiting for OpenAI background response") from None
        raise


def background_request(agent, request):
    """Recheck the actual route on every call, including after fallback."""
    run = getattr(agent, "_cron_background", None)
    if not isinstance(run, BackgroundRun) or agent.platform != "cron":
        return None

    if _eligible(agent, request.get("model")):
        return partial(run.submit, agent)
    if not run.warned:
        logger.info("openai_background not applied: unsupported route (%s, %s, %s)",
                    agent.provider, agent.api_mode, agent.model)
        run.warned = True
    return None
