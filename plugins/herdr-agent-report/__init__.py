"""Hermes plugin: report this pane's Hermes turn lifecycle to a Herdr server.

Herdr cannot classify Hermes panes by screen scraping: idle and working Hermes turn footers are
near-identical, so the ``hermes`` detection manifest matches nothing and every pane reports
``state: idle`` forever (``fallback_reason: default_known_agent_idle_fallback``). This plugin
bypasses screen detection entirely and pushes lifecycle events through Herdr's documented
custom-hook API (https://herdr.dev/tui/docs/add-herdr-support/):

    herdr pane report-agent <PANE_ID> --source hermes-agent-report --agent hermes-report --state ...
    herdr pane release-agent <PANE_ID> --source hermes-agent-report --agent hermes-report

SOURCE / AGENT LABEL CHOICE (verified live against herdr 0.9.5)
===============================================================
The docs require ``--source`` that does not start with ``herdr:`` (built-in integrations own
that prefix) and an ``--agent`` that is "your own agent's name, not the name of an agent Herdr
already supports". Both matter on 0.9.5: reports sent with ``--source herdr:hermes`` or with
``--agent hermes`` (a built-in kind) come back ``{"type":"ok"}`` but are silently never applied —
``pane get`` and ``agent list`` stay unchanged because the state is attributed to Herdr's own
hermes integration. ``hermes-agent`` is not a safe fallback either: Herdr's own hermes
detection manifest (``~/.local/state/herdr/agent-detection/remote/hermes.toml``) declares
``aliases = ["hermes-agent"]``, so BOTH ``hermes`` and ``hermes-agent`` are names Herdr already
owns — a report with ``--agent hermes-agent`` comes back ``{"type":"ok"}`` yet is silently
never applied to pane state either (that is why a first attempt with that label showed
idle/release transitions but never ``working``). With a distinct source + an agent label Herdr
does not claim, the same call takes effect immediately. Hence this plugin reports as source
``hermes-agent-report`` / agent ``hermes-report``; the pane shows a live "hermes-report"
lifecycle instead of a dead one.

STATE MAPPING — HOOK DISPATCH SEMANTICS VERIFIED IN CODE (not guessed)
=====================================================================

Both turn hooks fire exactly once per turn, so the mapping below yields exactly one ``working``
per turn and one ``idle`` when the turn truly settles — no working/idle flapping mid-turn even
in multi-step tool-loop turns:

* ``pre_llm_call`` -> ``working``. Fired once per turn from
  ``agent.turn_context._collect_pre_llm_call_context`` (turn setup, before the first LLM call).
* ``post_llm_call`` -> ``idle``. Fired once per turn from
  ``agent.turn_finalizer._apply_output_hooks`` ("fire ``post_llm_call`` once per turn after the
  tool loop" — see its docstring). It is NOT fired per LLM call inside the tool loop.
* ``pre_approval_request`` -> ``blocked``. Fired just before an approval transport opens
  (``tools/approval_prompt.py``, ``tools/approval_gateway_wait.py``); the kwargs carry
  ``command`` / ``session_key`` / ``surface`` and no ``platform``.
* ``post_approval_response`` -> ``working``. Fired when the approval is settled; the turn
  proceeds, and ``post_llm_call`` still idles the pane at turn end. Dedupe makes the
  ``blocked -> working`` resend cheap and skips redundant re-sends.
* ``on_session_finalize`` -> ``release-agent``. The true end-of-session seam
  (``hermes_cli/cli_shutdown.py`` ``_notify_session_finalize``, ``hermes_cli/oneshot.py``
  ``_close_agent``, ``tui_gateway/session_lifecycle.py``); it fires once when the CLI/TUI/one-shot
  session tears down.
* ``on_session_end`` is deliberately NOT used for release: ``agent/turn_finalizer.py`` fires it
  once PER TURN (its comment notes "CLI/gateway own session-end cleanup"), so hooking it would
  release (and thus un-identify) the Herdr pane agent after every turn in interactive sessions.

SESSION NAME -> PANE TITLE
=========================
Herdr shows the integration-reported title next to a pane's agent, and the Auto Title plugin
(kryptamine/herdr-auto-title) reads that field as "what this pane is working on" when it names tabs
and panes. So the Hermes session title is pushed there (`pane report-metadata --title`, same source /
agent label) — otherwise the panel is named after the command line that started Hermes
("hermes --resume --no-restore-cwd"), which is not a name anyone wants in a sidebar. Two inputs:
``session_title`` riding the turn hooks (a resumed pane and a silent rename both settle at the next
boundary) and ``on_session_title``, fired the moment the titler writes a name — including the retitle
Hermes runs after each successful context compaction, which is the case this exists for. Only the
reported title is touched, never the pane's own label: a name typed in Herdr stays the user's.

PLATFORM GATE
=============
This plugin only matters inside a Herdr pane. Pane identity resolves per hook as the
``pane_id`` kwarg (option B: the submitting CLI client's ``prompt.submit`` ``caller_pane`` param,
bound per turn by the gateway; the gateway process itself has no HERDR_* env) and falls back to
the process env — ``HERDR_ENV=1`` plus a non-empty ``HERDR_PANE_ID`` — for hooks that fire inside
the CLI process (non-gateway runs). Additionally, when a hook's
kwargs carry a ``platform`` value (the turn hooks always do), it must be one of the interactive
surfaces {"cli", "tui", "desktop", "acp"}; hooks that fire without a platform kwarg (the approval
hooks) are not platform-gated — pane identity is their boundary.

SAFETY RULES
============
* Monotonic ``--seq`` per process (``time.time_ns()`` bumped past the previous value under a
  lock) so late/out-of-order herdr CLI calls cannot overwrite a newer state.
* Consecutive identical states are deduped PER PANE (the identity that resolved the hook), so
  redundant hook firings never spam herdr and two panes driving one gateway stay independent.
* A failed (non-zero / raising) report reverts the dedupe memory so the next hook retry sends.
* Every hook call is wrapped: subprocess timeout 1s, stdout/stderr discarded, all exceptions
  swallowed — a broken ``herdr`` binary can never break the agent loop.
* Binaries resolve to ``HERDR_BIN_PATH`` when set (herdr-proof/test isolation), else ``herdr``.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

__all__ = ["register"]

_AGENT = "hermes-report"
_SOURCE = "hermes-agent-report"
_INTERACTIVE_PLATFORMS = {"cli", "tui", "desktop", "acp"}

_MESSAGES = {
    "working": "hermes turn in progress",
    "blocked": "waiting for approval",
    "idle": "hermes turn finished",
}

_STATE_LOCK = threading.Lock()
_LAST_REPORTED: dict[str, str] = {}  # pane id -> last state successfully pushed to herdr, for dedupe
_LAST_TITLE: dict[str, str] = {}  # pane id -> last pane title pushed to herdr, for dedupe
_LAST_SEQ = 0


def _pane_identity(kwargs: dict) -> str | None:
    """Return the Herdr pane id for this hook call, or None when absent.

    Turn/approval hooks run inside the GATEWAY process, whose env carries no HERDR_* (that env is
    Herdr's injection into the submitting client's pane). Option B plumbs the identity the other
    way: the CLI client sends the ``prompt.submit`` ``caller_pane`` param, the gateway binds it per
    turn (tui_gateway/prompt_turn.py) and exposes it to these hooks as the ``pane_id`` kwarg, which
    always wins here. The process env stays the fallback for hooks fired inside the CLI process
    itself (non-gateway runs), which never carry the kwarg."""
    pane = kwargs.get("pane_id")
    if isinstance(pane, str) and pane.strip():
        return pane.strip()
    if os.environ.get("HERDR_ENV") != "1":
        return None
    return os.environ.get("HERDR_PANE_ID", "").strip() or None


def _binary() -> str:
    return os.environ.get("HERDR_BIN_PATH") or "herdr"


def _next_seq() -> int:
    """Strictly monotonic sequence number for this process (herdr orders by --seq)."""
    global _LAST_SEQ
    with _STATE_LOCK:
        _LAST_SEQ = max(_LAST_SEQ + 1, time.time_ns())
        return _LAST_SEQ


def _run_herdr(args: list[str]) -> bool:
    """Run one fire-and-forget herdr CLI call. Never raises; True only on exit code 0."""
    command = [_binary(), *args]
    kwargs: dict = {
        "timeout": 0.25,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "start_new_session": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        result = subprocess.run(command, check=False, **kwargs)
    except Exception:
        return False
    return getattr(result, "returncode", 1) == 0


def _claim_state(pane_id: str, state: str) -> tuple[bool, str | None]:
    """Atomically switch the per-pane dedupe memory to *state* when it differs from the last
    successfully reported state for that pane. Returns ``(claimed, previous)``: claimed is False
    when the identical state was already reported (nothing to send). Keyed per pane: two panes
    driving the same gateway must dedupe independently."""
    with _STATE_LOCK:
        previous = _LAST_REPORTED.get(pane_id)
        if state == previous:
            return False, previous
        _LAST_REPORTED[pane_id] = state
        return True, previous


def _rollback_state(pane_id: str, state: str, previous: str | None) -> None:
    """Undo a claim whose herdr call failed, so the next hook retries sending."""
    with _STATE_LOCK:
        if _LAST_REPORTED.get(pane_id) == state:
            if previous is None:
                _LAST_REPORTED.pop(pane_id, None)
            else:
                _LAST_REPORTED[pane_id] = previous


def _clear_state(pane_id: str) -> None:
    with _STATE_LOCK:
        _LAST_REPORTED.pop(pane_id, None)


def _platform_allowed(kwargs: dict) -> bool:
    """Gate to interactive platforms only when the hook carries a platform value.

    Hook kwargs without ``platform`` (pre/post_approval_request) are never platform-gated here;
    the HERDR_ENV gate is their boundary."""
    platform = kwargs.get("platform")
    if platform in (None, ""):
        return True
    return platform in _INTERACTIVE_PLATFORMS


def _report_state(state: str, **kwargs: object) -> None:
    """Push one lifecycle state to the Herdr server for this pane. Never raises."""
    try:
        if not _platform_allowed(kwargs):
            return
        pane_id = _pane_identity(kwargs)
        if pane_id is None:
            return
        claimed, previous = _claim_state(pane_id, state)
        if not claimed:
            return
        ok = _run_herdr([
            "pane", "report-agent", pane_id,
            "--source", _SOURCE,
            "--agent", _AGENT,
            "--state", state,
            "--seq", str(_next_seq()),
            "--message", _MESSAGES.get(state, state),
        ])
        if not ok:
            _rollback_state(pane_id, state, previous)
    except Exception:
        return


def _release_agent(**kwargs: object) -> None:
    """Give the pane's agent identity back to Herdr at true session end. Never raises."""
    try:
        if not _platform_allowed(kwargs):
            return
        pane_id = _pane_identity(kwargs)
        if pane_id is None:
            return
        _clear_title(pane_id)  # the next session in this pane names itself
        if _run_herdr([
            "pane", "release-agent", pane_id,
            "--source", _SOURCE,
            "--agent", _AGENT,
            "--seq", str(_next_seq()),
        ]):
            _clear_state(pane_id)  # a fresh session in this pane must report working again
    except Exception:
        return


# ---------------------------------------------------------------------------
# Session title -> pane title
# ---------------------------------------------------------------------------
#
# Herdr shows a pane's integration-reported title next to the agent it recognized, and the
# Auto Title plugin (kryptamine/herdr-auto-title) reads exactly that field as "what this pane is
# working on" when it names tabs and panes. So pushing the Hermes session title here is what keeps
# the panel name aligned with the conversation instead of with the command line that started it
# ("hermes --resume --no-restore-cwd" is not a name anyone wants in a sidebar).
#
# The title arrives two ways: ``session_title`` on the turn hooks (fresh value every turn, so a
# resumed pane and a rename both settle) and ``on_session_title`` the moment the titler writes a new
# name — including the compaction retitle, which is the case this exists for.
#
# Only the reported title is touched, never the pane's own ``label``: a name the user typed in Herdr
# stays theirs, and Herdr's metadata title is display-only and source-scoped.


def _claim_title(pane_id: str, title: str) -> bool:
    """True when *title* differs from the last one pushed for this pane (dedupe)."""
    with _STATE_LOCK:
        if _LAST_TITLE.get(pane_id) == title:
            return False
        _LAST_TITLE[pane_id] = title
        return True


def _rollback_title(pane_id: str, previous: str | None) -> None:
    with _STATE_LOCK:
        if previous is None:
            _LAST_TITLE.pop(pane_id, None)
        else:
            _LAST_TITLE[pane_id] = previous


def _report_title(candidate: object, **kwargs: object) -> None:
    """Push the session's name as this pane's title. Never raises."""
    try:
        if not isinstance(candidate, str):
            return
        title = " ".join(candidate.split())
        if not title:
            return
        if not _platform_allowed(kwargs):
            return
        pane_id = _pane_identity(kwargs)
        if pane_id is None:
            return
        with _STATE_LOCK:
            previous = _LAST_TITLE.get(pane_id)
        if previous == title:
            return
        if not _claim_title(pane_id, title):
            return
        if not _run_herdr([
            "pane", "report-metadata", pane_id,
            "--source", _SOURCE,
            # No --agent: Herdr scopes an agent-tagged title to that agent label and drops it while
            # another label (its own `hermes` integration) is recognized on the pane — verified live
            # against herdr 0.9.5, where --agent hermes-report never surfaced. Source-scoped only.
            "--title", title,
            "--seq", str(_next_seq()),
        ]):
            _rollback_title(pane_id, previous)
    except Exception:
        return


def _clear_title(pane_id: str) -> None:
    """Drop this source's pane title (session ended); the next session reports its own."""
    with _STATE_LOCK:
        _LAST_TITLE.pop(pane_id, None)
    _run_herdr([
        "pane", "report-metadata", pane_id,
        "--source", _SOURCE,
        # Source-scoped, deliberately untagged: see _report_title (an --agent title is dropped while
        # Herdr's own `hermes` integration is the pane's recognized agent).
        "--clear-title",
        "--seq", str(_next_seq()),
    ])


def _sync_title(**kwargs: object) -> None:
    """Mirror the session name the hook carries onto the pane (no-ops without one)."""
    title = kwargs.get("session_title")
    if title:
        _report_title(title, **kwargs)


def _on_session_title(**kwargs: object) -> None:
    """A rename landed (titler, compaction retitle, or /title): push it immediately."""
    _report_title(kwargs.get("title"), **kwargs)


def _turn_started(**kwargs: object) -> None:
    _report_state("working", **kwargs)
    _sync_title(**kwargs)


def _turn_settled(**kwargs: object) -> None:
    _report_state("idle", **kwargs)
    _sync_title(**kwargs)


def register(ctx) -> None:
    ctx.register_hook("pre_llm_call", _turn_started)
    ctx.register_hook("post_llm_call", _turn_settled)
    ctx.register_hook("pre_approval_request", lambda **kw: _report_state("blocked", **kw))
    ctx.register_hook("post_approval_response", lambda **kw: _report_state("working", **kw))
    ctx.register_hook("on_session_title", _on_session_title)
    ctx.register_hook("on_session_finalize", _release_agent)
