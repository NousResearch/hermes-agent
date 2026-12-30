"""Chat completions against llama-server (sibling of ``chat_completion_helpers``).

Which requests go to llama-server, the turn-start health check that lets a recovered server try
again past the stale breaker, the one-replacement policy for a managed worker whose GPU backend
is in error state, and the live load / prompt-reading notice shown before the first token.
"""

from __future__ import annotations

import http.client
import json
import logging
import threading
import time
import urllib.request
from typing import Any, Optional
from urllib.parse import urlparse, urlsplit

from agent.error_classifier import _extract_status_code
from agent.errors import ManagedWorkerPoisonedError
from hermes_scope import carry
from utils import env_int

logger = logging.getLogger(__name__)


def _streams_llamacpp(agent) -> bool:
    """True when this agent's chat requests go to llama-server: the managed server, or a
    ``llamacpp`` provider endpoint. These requests always stream and ask for prompt progress
    (unless the user turned streaming off in config). A non-streamed request can't be cancelled
    through the router, so it would keep the server busy after Hermes gives up on it."""
    if getattr(agent, "api_mode", "") not in ("", "chat_completions"):
        return False
    from hermes_cli.local_runtime.capabilities import is_managed_provider

    return is_managed_provider(str(getattr(agent, "provider", "") or ""), str(getattr(agent, "base_url", "") or ""))


def stale_giveup() -> int:
    """Consecutive stale attempts after which calls fail at once; 0 turns the breaker off."""
    return env_int("HERMES_STREAM_STALE_GIVEUP", 5)


def _rejects_stream_options(exc: BaseException) -> bool:
    """A 400/422 whose body names ``stream_options`` as an unknown/extra field: strict
    OpenAI-compatible endpoints (Azure AI Foundry MaaS, Pydantic ``extra_forbidden``) reject
    the usage extension outright (#9705). Distinct from "stream not supported", which turns
    streaming off on this route (``_disable_streaming`` is a route verdict)."""
    if getattr(exc, "status_code", None) not in (400, 422):
        return False
    body = f"{getattr(exc, 'body', '') or ''} {exc}".lower()
    return "stream_options" in body and any(
        k in body for k in ("extra", "not supported", "unrecognized", "unexpected", "unknown"))


def _local_server_answers(agent) -> bool:
    """True when the llama-server behind *agent* answers ``/health`` within a few seconds."""
    parts = urlsplit(str(getattr(agent, "base_url", "") or ""))
    if not parts.scheme or not parts.hostname:
        return False
    # "localhost" can resolve to ::1 first and wait out a timeout on a server bound to IPv4.
    netloc = parts.netloc.replace("localhost", "127.0.0.1", 1) if parts.hostname == "localhost" else parts.netloc
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{parts.scheme}://{netloc}/health", timeout=3) as response:
            return response.status == 200
    except (OSError, ValueError, http.client.HTTPException):
        return False


def retry_recovered_local_server(agent) -> bool:
    """Turn start: when the stale breaker is open, the agent talks to llama-server, and the
    server answers its health check, let one attempt through. Within a turn the breaker stops
    endless retries; across turns, a local server that crashed or fell behind and has since
    recovered gets the user's next message instead of an instant error. The router answers
    ``/health`` even while its model is stuck, so one more stale attempt shuts the breaker again."""
    from agent.chat_completion_helpers import _stale_streak

    giveup, streak = stale_giveup(), _stale_streak(agent)
    if giveup <= 0 or streak < giveup or not _streams_llamacpp(agent) or not _local_server_answers(agent):
        return False
    logger.info("Local model server answers its health check after %d stale attempts; trying once more.", streak)
    agent._consecutive_stale_streams = giveup - 1
    return True


# The router forwards a child's lines through a pipe, so the verdict can trail the 500 it explains.
_VERDICT_GRACE_S = 1.0


def _is_compute_error(e: Exception) -> bool:
    """llama-server's 5xx for a failed decode (``srv send_error: ... Compute error.``)."""
    status = _extract_status_code(e)
    return status is not None and status >= 500 and "compute error" in str(e).lower()


def _managed_supervisor_for(agent) -> Optional[Any]:
    """This process's ``LlamaServerSupervisor`` when ``agent.base_url`` is its router, else None.
    A router another Hermes process owns (state file only) cannot be recycled from here."""
    from hermes_cli.local_runtime.bootstrap import get_supervisor

    sup = get_supervisor()
    if sup is None:
        return None
    base = urlparse(str(getattr(agent, "base_url", "") or "")).netloc.lower()
    return sup if base and base == urlparse(sup.base_url).netloc.lower() else None


class PoisonedWorkerRecovery:
    """One API call's budget for a managed worker stuck in GPU error state (Metal after an OOM,
    #132778): replace it once, retry once, then fail visibly. Shared by the streaming and
    non-streaming paths.

    A dead connection, a healthy server's 5xx and a poisoned backend are three failure classes;
    only the last is deterministic for the child, and only the child's own log line proves it.
    """

    def __init__(self, agent, model: str, supervisor):
        self.agent = agent
        self.model = model
        self.supervisor = supervisor
        self.replaced = False
        self.dispatched = 0

    @classmethod
    def start(cls, agent, api_kwargs: dict) -> Optional[PoisonedWorkerRecovery]:
        """None for any route this process cannot recycle."""
        sup = _managed_supervisor_for(agent)
        model = str(api_kwargs.get("model") or "")
        return cls(agent, model, sup) if sup is not None and model else None

    def note_dispatch(self) -> None:
        """Call before each request: records which child instance it goes to."""
        self.dispatched = self.supervisor.router_log.generation(self.model)

    def _find_verdict(self) -> tuple[int, Optional[str], bool]:
        """(current generation, error-state line, whether it is the current child's). Also looks at
        instances replaced since dispatch: a late failure from an old child another session already
        replaced is retried on the newer one, never answered by killing it."""
        log = self.supervisor.router_log
        deadline = time.monotonic() + _VERDICT_GRACE_S
        while True:
            current = log.generation(self.model)
            line = log.verdict(self.model, current)
            if line is not None:
                return current, line, True
            for generation in range(max(self.dispatched, 1), current):
                line = log.verdict(self.model, generation)
                if line is not None:
                    return current, line, False
            if time.monotonic() >= deadline:
                return current, None, False
            time.sleep(0.05)

    def should_recover(self, error: Exception) -> Optional[tuple[int, bool, str]]:
        """None = not this failure class, the ordinary retry policy applies. Raises
        ``ManagedWorkerPoisonedError`` when the one replacement is already spent."""
        if not _is_compute_error(error) or getattr(self.agent, "_interrupt_requested", False):
            return None  # a pending /stop belongs to the loop's pre-retry interrupt check
        generation, evidence, is_current = self._find_verdict()
        if evidence is None:
            return None
        if self.replaced:
            logger.error("Managed worker for %s is poisoned again after its replacement: %s [%s]",
                         self.model, error, evidence)
            raise ManagedWorkerPoisonedError(self.model, str(error), generation=generation)
        return generation, is_current, evidence

    def replace(self, found: tuple[int, bool, str]) -> None:
        """Put a fresh child in place of the condemned one (a no-op when someone already has).
        Waits interruptibly: a model load takes minutes and /stop must not."""
        generation, is_current, evidence = found
        self.replaced = True
        if not is_current:
            return
        logger.warning("Managed worker for %s is poisoned (%s); recycling it before one retry",
                       self.model, evidence)
        self.agent._emit_warning(
            f"⚠️ The local model worker for {self.model} hit an unrecoverable GPU compute error "
            "(out of memory) — replacing it and retrying once.")
        done = threading.Event()
        failure: list[Exception] = []

        def _recycle() -> None:
            try:
                self.supervisor.recycle_model(self.model, generation)
            except Exception as exc:  # health: allow BLE001 -- handed to the waiting thread, which logs it and fails the turn
                failure.append(exc)
            finally:
                done.set()

        threading.Thread(target=carry(_recycle), name="llamacpp-recycle", daemon=True).start()
        while not done.wait(0.2):
            if getattr(self.agent, "_interrupt_requested", False):
                raise InterruptedError("Agent interrupted while replacing the local model worker")
            self.agent._touch_activity(f"replacing the local model worker for {self.model}")
        if failure:
            logger.error("Managed worker for %s could not be recycled: %s", self.model, failure[0])
            raise ManagedWorkerPoisonedError(
                self.model, f"the replacement could not be started: {failure[0]}", generation=generation)


def call_with_worker_recovery(agent, api_kwargs: dict, send):
    """Run the non-streaming request ``send()`` under the same one-replacement policy."""
    recovery = PoisonedWorkerRecovery.start(agent, api_kwargs)
    if recovery is None:
        return send()
    while True:
        recovery.note_dispatch()
        try:
            return send()
        except Exception as error:
            found = recovery.should_recover(error)
            if found is None:
                raise
            recovery.replace(found)


def recover_streaming_worker(call, error: Exception) -> Optional[bool]:
    """``_StreamingCall``'s pre-delivery hook for ``PoisonedWorkerRecovery``, ahead of the unmask probe it
    pre-empts. True = retry on the replacement; False = terminal; None = the ordinary policy applies."""
    recovery = call._worker_recovery
    if recovery is None or call.deltas_were_sent["yes"]:
        return None
    try:
        found = recovery.should_recover(error)
        if found is None:
            return None
        call._cancel_current_stream_attempt("poisoned_worker_recycle")
        call.clients.close_once("poisoned_worker_recycle")
        stale_timeout = call._stream_stale_timeout
        call._stream_stale_timeout = float("inf")  # a model load is not the dead attempt's silence
        try:
            recovery.replace(found)
        finally:
            call._stream_stale_timeout = stale_timeout
            call.last_chunk_time["t"] = time.time()
    except ManagedWorkerPoisonedError as poisoned:
        call.result["error"] = poisoned
        return False
    # Not a network retry: like the stream_options compat retry it must not consume (or
    # overrun) the transient budget, or a last-attempt strike ends the loop with no result.
    call._compat_retries += 1
    return True


def _managed_local_load_notice(agent, api_kwargs: dict) -> Optional[str]:
    """Live phase notice ("⏳ loading <model> into memory — N%" / "⚙ processing
    prompt — P%") while the managed local server works before the first token;
    None when neither applies. Otherwise a cold load reads as a generic stall."""
    try:
        base = str(getattr(agent, "base_url", "") or "")
        if not base:
            return None
        from agent.chat_completion_helpers import estimate_request_context_tokens
        from hermes_cli.local_runtime.load_progress import get_loading_progress, get_prefill_progress
        from hermes_cli.local_runtime.supervisor import state_path
        state = json.loads(state_path().read_text(encoding="utf-8-sig"))
        managed = urlparse(str(state.get("base_url", ""))).netloc.lower()
        if not managed or urlparse(base).netloc.lower() != managed:
            return None
        model = str(api_kwargs.get("model", ""))
        progress = get_loading_progress().get(model)
        if progress is not None:
            return (f"⏳ loading {model} into memory — {progress['percent']}% "
                "(responses start once the model is loaded)")
        prefill = get_prefill_progress(model)
        if prefill is None:
            return None
        processed = int(prefill["processed"])
        total = estimate_request_context_tokens(api_kwargs)
        if total and total >= processed:
            return f"⚙ processing prompt — {max(0, min(100, round(processed / total * 100)))}%"
        # Counter past the estimate (estimator undercounted): no honest denominator, label-only.
        return "⚙ processing prompt"
    except Exception:
        # A status line must never break the stream it describes.
        logger.debug("local load notice unavailable", exc_info=True)
        return None
