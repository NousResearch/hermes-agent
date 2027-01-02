"""Gateway slash-command handlers for GatewayRunner: lifted out of ``gateway/run.py`` into a mixin
so ``self._handle_*_command`` keeps resolving via the MRO.  Cohesive clusters live in the sibling
mixins (``slash_commands_model/_session/_status/_goals``); this module keeps the shared helpers plus
the one-off commands.  run.py helpers are imported lazily."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib
import inspect
import logging
import os
import re
import shlex
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal, Optional, Union

from agent.i18n import t
from gateway.agents_listing import record_bg_run, record_job
from gateway.chat_mute import any_mutes, clear_chat_mute, event_muted, format_remaining, parse_mute_duration, set_chat_mute
from gateway.config import HomeChannel, Platform, PlatformConfig, persist_home_channel
from gateway.platforms.base import BasePlatformAdapter, EphemeralReply, is_schedule_kind
from gateway.platforms.base_exec_approval import code_fence
from gateway.platforms.event import MessageEvent, TextReply
from gateway.session import AsyncSessionStore, is_single_principal_session
from gateway.session_detached import chat_running_key
from gateway.session_transcript import TranscriptReadError
from gateway.slash_access import policy_for_runner_source
from gateway.slash_commands_goals import GatewayGoalCommandsMixin
from gateway.slash_commands_model import GatewayModelCommandsMixin
from gateway.slash_commands_session import GatewaySessionCommandsMixin
from gateway.slash_commands_login import GatewayLoginCommandsMixin
from gateway.slash_commands_status import GatewayStatusCommandsMixin, history_unreadable
from hermes_cli.config import atomic_config_write, cfg_get
from utils import atomic_json_write, is_truthy_value
from hermes_cli._startup_fast import project_root_str

logger = logging.getLogger("gateway.run")


# /rollback result keys -> i18n line for files the safe restore left alone.
_ROLLBACK_SKIP_LINES = (("skipped_user_edits", "gateway.rollback.kept_user_edits"),
                        ("skipped_oversize", "gateway.rollback.kept_oversize"),
                        ("failed_deletes", "gateway.rollback.failed_deletes"))

# /busy input modes -> (status-card behavior key, set-confirmation behavior key); text via t().
_BUSY_MODE_BEHAVIOR = {
    "queue": ("gateway.busy.behavior_queue_short", "gateway.busy.behavior_queue_long"),
    "steer": ("gateway.busy.behavior_steer_short", "gateway.busy.behavior_steer_long"),
    "interrupt": ("gateway.busy.behavior_interrupt_short", "gateway.busy.behavior_interrupt_long"),
}

# /diff argument -> diff mode (unknown args leave the mode unchanged).
_DIFF_MODE_BY_ARG = {**dict.fromkeys(("staged", "--staged", "cached", "--cached"), "staged"),
                     **dict.fromkeys(("all", "--all", "head"), "all"), "session": "session"}

# /voice subcommand -> stored mode (None = auto-TTS disabled), confirmation i18n key.
_VOICE_MODE_BY_ARG = {
    **dict.fromkeys(("on", "enable"), ("voice_only", "gateway.voice.enabled_voice_only")),
    **dict.fromkeys(("off", "disable"), ("off", "gateway.voice.disabled_text")),
    "tts": ("all", "gateway.voice.tts_enabled")}

# /footer argument -> new enabled state ("" toggles; anything else is a usage error).
_FOOTER_STATE_BY_ARG = {**dict.fromkeys(("on", "enable", "true", "1"), True),
                        **dict.fromkeys(("off", "disable", "false", "0"), False)}

# /approve modifier tokens -> approval choice (default "once").
_APPROVE_CHOICE_BY_ARG = {**dict.fromkeys(("always", "permanent", "permanently"), "always"),
                          **dict.fromkeys(("session", "ses"), "session")}


_WINDOWS_UPDATE_HELPER = """
import os, subprocess, sys
output_path, exit_code_path, cmd = sys.argv[1], sys.argv[2], sys.argv[3:]
env = dict(os.environ, PYTHONUNBUFFERED="1")
with open(output_path, "wb") as f:
    rc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).wait(timeout=3600)
# Temp + replace: the gateway watcher polls the exit code and reads an empty file as failure.
with open(exit_code_path + ".tmp", "w", encoding="utf-8") as f:
    f.write(str(rc))
os.replace(exit_code_path + ".tmp", exit_code_path)
""".strip()


def _nested_dict(root: dict, *keys: str) -> dict:
    """Walk/create ``root[k1][k2]...`` as dicts, replacing any non-dict value on the path."""
    for k in keys:
        if not isinstance(root.get(k), dict):
            root[k] = {}
        root = root[k]
    return root


def _write_raw_config_leaf(config_path: Path, keys: tuple, value) -> None:
    """Set one leaf through a strict raw round-trip. The behavioral read is fail-open (``{}``) and
    expanded, so writing it back wipes the file after a read error and persists ``${VAR}`` values."""
    from hermes_cli.config import read_user_config_raw
    raw = read_user_config_raw(config_path)
    *parents, leaf = keys
    _nested_dict(raw, *parents)[leaf] = value
    atomic_config_write(config_path, raw)


def _preview(platform, text: str, limit: int = 60) -> str:
    """Quote of a /bg or /btw prompt. Scrubbed before it is cut: half a key matches no pattern."""
    from gateway.run import _sanitize_gateway_final_response
    text = _sanitize_gateway_final_response(platform, text, replace_errors=False)
    return text[:limit] + ("..." if len(text) > limit else "")


def _execute(command: str, **ctx_kwargs):
    """Run *command* through the shared slash executor on the gateway surface."""
    from hermes_cli.slash_exec import CommandContext, execute_command
    return execute_command(command, CommandContext(surface="gateway", **ctx_kwargs))


def _restart_notify_payload(event: MessageEvent) -> dict:
    """Requester routing info so the new gateway process can notify them once back online.
    ``profile`` is persisted so the notice leaves through the requester's own profile bot after the
    restart (a bare platform lookup would resolve the default profile's adapter)."""
    source = event.source
    data = {"platform": source.platform.value if source.platform else None,
            "chat_id": source.chat_id, "chat_type": source.chat_type}
    if source.delivered_via_upstream_relay is True:
        data["delivered_via_upstream_relay"] = True
        data.update({k: getattr(source, k) for k in ("user_id", "scope_id") if getattr(source, k)})
    optional = (("thread_id", source.thread_id), ("message_id", event.message_id),
                ("profile", getattr(source, "profile", None)))
    data.update({k: v for k, v in optional if v})
    return data


def _spawn_detached_update(hermes_cmd, output_path, exit_code_path) -> None:
    """Spawn ``hermes update --gateway`` detached so it survives the gateway restart it may trigger.
    setsid is portable (works where ``systemd-run --user`` lacks a D-Bus session); ``--gateway``
    enables file-based IPC so interactive prompts are forwarded; PYTHONUNBUFFERED lets the gateway
    stream output live.  Windows has no setsid: an inline helper runs the updater as a module under
    this interpreter (not venv\\Scripts\\hermes.exe — that shim holds its own file open, and the
    update must replace it), redirects both outputs to one file and writes the exit code."""
    import shutil
    import subprocess
    # v0.23.6 processes cache hermes_cli._subprocess_compat at boot before reap_in_background existed.
    reap = getattr(importlib.import_module("hermes_cli._subprocess_compat"), "reap_in_background", None)
    if sys.platform == "win32":
        from hermes_cli._subprocess_compat import popen_detached
        # detached-spawn: ok — /update runs `hermes update`, which must outlive the gateway it restarts
        proc = popen_detached(
            [sys.executable, "-c", _WINDOWS_UPDATE_HELPER, str(output_path), str(exit_code_path),
             sys.executable, "-m", "hermes_cli.main", "update", "--gateway"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if reap is not None:
            reap(proc)
        return
    hermes_cmd_str = " ".join(shlex.quote(part) for part in hermes_cmd)
    update_cmd = (
        f"PYTHONUNBUFFERED=1 {hermes_cmd_str} update --gateway"
        f" > {shlex.quote(str(output_path))} 2>&1; "
        # Avoid `status=$?`: `status` is read-only in zsh and this template is reused in
        # macOS/zsh operator wrappers, so keep it zsh-safe even though bash runs it here.
        # Temp + mv: the gateway watcher polls the exit code and reads an empty file as failure.
        f"rc=$?; printf '%s' \"$rc\" > {shlex.quote(str(exit_code_path) + '.tmp')}"
        f" && mv -f {shlex.quote(str(exit_code_path) + '.tmp')} {shlex.quote(str(exit_code_path))}")
    # Preferred: setsid creates a new session, fully detached; fallback start_new_session=True
    # calls os.setsid() in the child.
    setsid_bin = shutil.which("setsid")
    argv = [setsid_bin, "bash", "-c", update_cmd] if setsid_bin else ["bash", "-c", update_cmd]
    # detached-spawn: ok — /update runs `hermes update`, which must outlive the gateway it restarts
    proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    if reap is not None:
        reap(proc)  # the gateway outlives most /update runs: an unreaped child is a zombie until restart


def _home_thread_from_source(source) -> Optional[str]:
    """The thread id /sethome should persist on the home target, or None.  Slack thread-per-message
    keying stamps a top-level message's own id as ``source.thread_id`` (a session key, not a
    location); persisting it would pin HOME to that ephemeral thread.  A thread id equal to the
    message's own id is synthetic and dropped; a real thread (id = parent's) is kept."""
    thread_id = getattr(source, "thread_id", None)
    if not thread_id:
        return None
    synthetic = (getattr(source, "platform", None) == Platform.SLACK and getattr(source, "message_id", None)
                 and str(thread_id) == str(source.message_id))
    return None if synthetic else str(thread_id)



def _local_audio_status_lines(source) -> list[str]:
    """``/voice status`` from a local TUI/Desktop session: this host's microphone/speaker and the
    PortAudio device list (``voice.input_device`` / ``voice.output_device``). Chat platforms never
    get it: their users are not at this machine."""
    if getattr(source, "platform", None) != Platform.LOCAL:
        return []
    from speech.voice.mode import _describe_audio_devices
    devices = _describe_audio_devices()
    return ["", *devices] if devices else []


def _all_job_cards(cards: list) -> bool:
    """Every approval answered is a "Schedule this job?" / "Change this job?" card."""
    return bool(cards) and all(is_schedule_kind(str(card.get("kind") or "command")) for card in cards)


_JOB_NUMBERS = re.compile(r"\d+(?:,\d+)*,?")
# The words that name which card a typed answer is for when a command and a job suggestion both wait.
_ANSWER_TARGETS = ("jobs", "command")


def _job_selection(args: list[str], *, closed: bool = False) -> Optional[list[int]] | str:
    """The 1-based jobs ``/approve 1,3`` / ``/approve 1 3`` keeps, None when it names none, or the first
    argument that is not readable (``1-2``, ``-1``, ``1,x``): that selects nothing, never "every job".

    ``closed`` (a batched job card is waiting): the grammar is closed, so every argument must be a known
    choice word, ``all`` or job numbers; ``/approve none`` or ``/approve one`` answers nothing rather
    than keeping every job. Other approvals keep their open grammar (unknown words are ignored)."""
    numbers = []
    for arg in args:
        if arg in _APPROVE_CHOICE_BY_ARG or arg in ("all", *_ANSWER_TARGETS):  # which card: not a job number
            continue
        if not _JOB_NUMBERS.fullmatch(arg):
            if closed or re.search(r"[\d,-]", arg):  # meant as a selection, but not readable as one
                return arg
            continue
        numbers += [int(n) for n in arg.split(",") if n]
    return sorted(set(numbers)) if numbers else None


@dataclass(frozen=True)
class _ApproveSelection:
    """What a typed ``/approve`` names. ``None`` fields were not named; *refusal* is the i18n key of the
    reply when it names, or could name, both a command and a job card: then nothing is answered."""
    target: Literal["jobs", "command"] | None = None
    jobs: list[int] | None = None  # the jobs of a card it keeps
    commands: list[int] | None = None  # numbers from the list of waiting commands
    unreadable: str | None = None  # an argument meant as numbers that is none (``1-2``)
    refusal: str | None = None


def _approve_selection(session_key: str, args: list[str]) -> _ApproveSelection:
    """``/approve 1,3`` (or ``1 3``) means jobs while a card listing or suggesting jobs waits, else commands.
    A number that a list of commands gave out in this session needs the word ``jobs`` to mean a job."""
    from approval.gate import list_gateway_approvals
    from approval.schedule_card import is_optional_card, names_listed_approval
    cards = list_gateway_approvals(session_key)
    include = _job_selection(args, closed=any(card.get("jobs") for card in cards))
    if all(word in args for word in _ANSWER_TARGETS):  # one answer, one card
        return _ApproveSelection(refusal="gateway.approve.choose_card")
    target = next((word for word in _ANSWER_TARGETS if word in args), None)
    if not isinstance(include, list):
        return _ApproveSelection(target, unreadable=include)
    job_cards = [card for card in cards if card.get("jobs") or is_optional_card(card)]
    if target is None and job_cards and names_listed_approval(session_key, include):
        return _ApproveSelection(refusal="gateway.approve.suggestion_waiting" if len(job_cards) == len(cards)
                                 else "gateway.approve.choose_card")
    if target == "jobs" or (target is None and job_cards):
        return _ApproveSelection("jobs", jobs=include)
    return _ApproveSelection("command", commands=include)


def _request_rows(requests: list[tuple[str, str]]) -> list[str]:
    """One short line per ``(body, reason)``. A long body keeps its start and its end. Requests that would
    look the same also show their reason (same body) or the part where they differ, so no number is a guess."""
    bodies = [body for body, _reason in requests]
    texts = [f"{body} — {reason}" if reason not in ("", body) and bodies.count(body) > 1 else body
             for body, reason in requests]
    rows = [text if len(text) <= 160 else f"{text[:100]} … {text[-57:]}" for text in texts]

    def alike(i: int) -> list[str]:
        return [other for other, row in zip(texts, rows, strict=True) if row == rows[i] and other != texts[i]]

    parted = []
    for i, text in enumerate(texts):
        at = max((len(os.path.commonprefix([text, other])) for other in alike(i)), default=None)
        row = rows[i] if at is None else f"{text[:100]} … {text[max(at - 20, 0):at + 40]} … {text[-57:]}"
        parted.append(min(row, text, key=len))
    rows = parted
    return [text if alike(i) else rows[i] for i, text in enumerate(texts)]


def _choose_command_text(session_key: str, prefix: str) -> str:
    """The reply to an approve that did not say which waiting command it means: a numbered list. Each line
    is only a reminder of a prompt already shown in full, so it is short (:func:`_request_rows`)."""
    from approval.schedule_card import number_required_approvals
    from gateway.run import _redact_approval_command
    from gateway.run_turn_runner_approval_text import kind_and_body
    requests = []
    waiting = number_required_approvals(session_key)
    if not waiting:  # answered or timed out just now
        return t("gateway.approve.no_pending")
    for _number, card in waiting:
        reason = _redact_approval_command(card.get("description") or "")
        _kind, body = kind_and_body(card, _redact_approval_command(card.get("command", "")), reason)
        requests.append(("⏎".join(body.strip().splitlines()), "⏎".join(reason.strip().splitlines())))
    suggestion = _suggestion_still_waiting(session_key)
    listed = "\n".join(f"{number}. {row}" for (number, _card), row in zip(waiting, _request_rows(requests), strict=True))
    fence = code_fence(listed)
    # TextReply: a quoted command nobody approved must not get the files or images it names sent.
    return TextReply(t("gateway.approve.choose_command", approve=f"{prefix}approve{' command' if suggestion else ''}",
                       number=waiting[0][0], deny=f"{prefix}deny") + f"\n{fence}\n{listed}\n{fence}{suggestion}")


def _suggestion_still_waiting(session_key: str) -> str:
    """After a typed answer settled something else: the line saying a job suggestion still waits, and how
    to answer it, so a bare ``/approve`` that went to the command is never mistaken for the jobs' answer."""
    from approval.schedule_card import typed_answer_targets
    return "\n" + t("gateway.approve.suggestion_waiting") if typed_answer_targets(
        session_key, target="jobs", resolve_all=False) else ""


def _approved_text(choice: str, count: int, cards: list, include: Optional[list] = None) -> str:
    """A typed ``/approve``'s reply. A job card is no command: the reply names the jobs it kept, every job
    of a batched card unless ``/approve 1,3`` picked some (a Desktop viewer may have unticked others)."""
    if not _all_job_cards(cards):
        return t(f"gateway.approve.{choice}_{'plural' if count > 1 else 'singular'}", count=count)
    rows = [job for card in cards for job in card.get("jobs") or () if isinstance(job, dict)]
    kept = [str(job.get("name") or "") for job in rows if include is None or int(job.get("index", 0)) in include]
    if include is not None and len(kept) < len(rows):
        return t("gateway.approve.job_allowed") + "\n" + t(
            "gateway.approve.kept_some_jobs", kept=len(kept), total=len(rows), names=", ".join(f'"{n}"' for n in kept))
    return t("gateway.approve.job_allowed") + (
        "\n" + t("gateway.approve.kept_jobs", count=len(kept), names=", ".join(f'"{n}"' for n in kept)) if kept else "")


class GatewaySlashCommandsMixin(
    GatewayLoginCommandsMixin,
    GatewayModelCommandsMixin,
    GatewaySessionCommandsMixin,
    GatewayStatusCommandsMixin,
    GatewayGoalCommandsMixin):
    """In-session slash-command handlers for GatewayRunner (plus the helpers the sibling mixins share)."""

    async_session_store: AsyncSessionStore

    # ------------------------------------------------------------------ shared helpers
    def _cached_agent_for(self, session_key: str, *, lockless_fallback: bool = False):
        """Peek the cached AIAgent for *session_key* without evicting it, or None. Entries are
        ``(agent, signature, ...)`` tuples (bare agents from test doubles accepted). Historical callers
        read the cache ONLY under ``_agent_cache_lock`` and got None when a fixture that skipped
        ``__init__`` had no lock; the manual codex ``/compress`` path was the one exception that read
        lock-free (``lockless_fallback=True``)."""
        cache = getattr(self, "_agent_cache", None)
        lock = getattr(self, "_agent_cache_lock", None)
        if cache is None or (lock is None and not lockless_fallback):
            return None
        try:
            if lock:
                with lock:
                    entry = cache.get(session_key)
            else:
                entry = cache.get(session_key)
        except Exception:
            return None
        return (entry[0] if entry else None) if isinstance(entry, (tuple, list)) else entry or None

    def _resident_agent_for(self, session_key: str):
        """The live running agent for *session_key*, else the cached one, else None. The pending
        sentinel (a run that is starting) never counts as a usable agent."""
        from gateway.run import _AGENT_PENDING_SENTINEL
        agent = self._running_agents.get(session_key)
        if agent is not None and agent is not _AGENT_PENDING_SENTINEL:
            return agent
        return self._cached_agent_for(session_key)

    @staticmethod
    def _session_db_unavailable_reply() -> str:
        from storage_user_copy import format_session_db_unavailable
        return format_session_db_unavailable(prefix=t("gateway.shared.session_db_unavailable_prefix"))

    def _reply_metadata(self, event: MessageEvent):
        """Thread/reply metadata for an outbound send anchored on *event*."""
        return self._thread_metadata_for_source(event.source, self._reply_anchor_for_event(event))

    def _adapter_and_key_for(self, event: MessageEvent):
        """``(adapter, session_key)`` for the event's source, either None when no source. The source's
        OWN transport (profile-aware, fail-closed) — ``self.adapters`` is the default profile's map."""
        if not event.source:
            return None, None
        return self._delivery_adapter_for(event.source), self._session_key_for_source(event.source)

    def _telegramized_command_reply(self, event: MessageEvent, text: str) -> str:
        from gateway.run import _telegramize_command_mentions
        return _telegramize_command_mentions(text, getattr(getattr(event, "source", None), "platform", None))

    def _checkpoint_manager(self, source=None):
        """A CheckpointManager from a local session's frozen policy, else gateway config; None when disabled."""
        from gateway.run import _checkpoint_agent_kwargs, _load_gateway_config
        from gateway.session_authorities import active_authority
        from gateway.session_policy import policy_for_source
        from agent.checkpoints.manager import CheckpointManager
        policy = policy_for_source(self, source) if source is not None else None
        cp = _checkpoint_agent_kwargs(policy.config(active_authority(self), secrets=False) if policy
                                      else _load_gateway_config())
        if not cp["checkpoints_enabled"]:
            return None
        # AIAgent kwargs are ``checkpoint_<field>``; CheckpointManager takes the bare field names.
        fields = {k[len("checkpoint_"):]: v for k, v in cp.items() if k.startswith("checkpoint_")}
        return CheckpointManager(enabled=True, **fields)

    def _write_approval_setter(self, section: str, event: MessageEvent):
        """``set_mode_fn`` for /memory and /skills: persist ``<section>.write_approval``. Raw read is
        correct for the write-back round-trip (merged defaults must not be persisted back to the
        user's file); the cached agent is dropped so the setting takes effect next message."""
        from gateway.run import _gateway_config_home
        # Persist to config (default) unless --session opted out, mirroring the text /model command path
        # above so a picked model survives across sessions like a typed one (#49066).
        from hermes_cli.config import read_user_config_raw
        config_path = _gateway_config_home() / "config.yaml"
        session_key = self._session_key_for_source(event.source)

        def _set_approval(enabled: bool):
            user_config = read_user_config_raw(config_path)
            user_config.setdefault(section, {})["write_approval"] = bool(enabled)
            atomic_config_write(config_path, user_config)
            # Evict any cached agent for this session so the next message rebuilds with the correct
            # session_id end-to-end — mirrors /branch and /reset. Without this, the cached AIAgent (and its
            # memory provider, which cached `_session_id` during initialize()) keeps writing into the wrong
            # session's record. See #6672.
            self._evict_cached_agent(session_key)
        return _set_approval

    async def _deliver_approval_confirmation(self, event: MessageEvent, confirmation_text: str, verb: str):
        """Return *confirmation_text* for normal delivery, or push it on native-streaming adapters
        (WeCom msgtype:"stream"), which need it sent directly with control-lane metadata (reliable
        proactive send, not the finalized reply stream). ``is not True``: mocks auto-create attrs."""
        source = event.source
        adapter = self._delivery_adapter_for(source)  # the receiving bot, not the default profile's
        if adapter:
            adapter.resume_typing_for_chat(source.chat_id)  # agent is about to continue
        if getattr(adapter, "SUPPORTS_NATIVE_STREAMING", False) is not True:
            return confirmation_text
        if adapter:
            try:
                await adapter.send(
                    source.chat_id, confirmation_text, reply_to=event.message_id,
                    metadata={"is_approval_prompt": True, "force_proactive_send": True})
            except Exception as exc:
                logger.warning("Failed to send /%s confirmation to %s: %s", verb, source.chat_id,
                               exc, exc_info=True)
        return None

    def _typed_command_prefix_for(self, platform) -> str:
        """The prefix users can always type to reach Hermes commands (adapter ``typed_command_prefix``,
        default "/"). Slack and Matrix use "!" because typed "/" is blocked/reserved there; their
        adapters rewrite "!command" to "/command"."""
        adapter = self.adapters.get(platform) if getattr(self, "adapters", None) else None
        return getattr(adapter, "typed_command_prefix", "/") if adapter is not None else "/"

    def _terminal_cwd(self) -> str:
        from terminal_backends.terminal_scope import terminal_env
        return terminal_env("TERMINAL_CWD", str(Path.home()))

    @staticmethod
    def _display_config_target(event: MessageEvent):
        """``(config.yaml path, platform config key)`` for the per-platform display settings."""
        from gateway.run import _gateway_config_home, _platform_config_key
        return _gateway_config_home() / "config.yaml", _platform_config_key(event.source.platform)

    async def _handle_profile_command(self, event: MessageEvent) -> str:
        """Handle /profile — show the profile serving this source and its home.  On a multiplexed
        gateway the process-level profile is the multiplexer's own ("default" in every chat), so
        with ``multiplex_profiles`` on report ``source.profile`` and resolve home under that
        profile's runtime scope; when off the stamp is ignored, mirroring ``_run_agent``."""
        from hermes_constants import display_hermes_home
        source = getattr(event, "source", None)
        profile_name = display = ""
        if getattr(getattr(self, "config", None), "multiplex_profiles", False):
            profile_name = (getattr(source, "profile", "") or "").strip()
            try:
                from gateway.run import _profile_runtime_scope
                with _profile_runtime_scope(self._resolve_profile_home_for_source(source)):
                    display = display_hermes_home()
            except Exception:
                display = display_hermes_home()

        # Shared executor resolves process-level fallbacks; the multiplexed per-source overrides
        # (when any) ride in via options.
        reply = _execute("profile", options={"profile_name": profile_name, "home_display": display})
        return "\n".join([t("gateway.profile.header", profile=reply.data["profile"]),
                          t("gateway.profile.home", home=reply.data["home"])])

    async def _handle_whoami_command(self, event: MessageEvent) -> str:
        """Handle /whoami — platform, DM-vs-group scope, tier and runnable commands (always allowed)."""
        from gateway.slash_access import display_command, policy_for_runner_source
        source = event.source
        policy = policy_for_runner_source(self, source)
        platform = source.platform.value if source and source.platform else "?"
        chat_type = ((source.chat_type if source else "") or "dm").lower()
        scope = t("gateway.whoami.scope_dm" if chat_type in {"dm", "direct", "private", ""} else "gateway.whoami.scope_group")
        user_id = (source.user_id if source else None) or "?"
        head = t("gateway.whoami.header", platform=platform, scope=scope, user_id=user_id)
        if not policy.enabled:
            return head + t("gateway.whoami.tier_unrestricted")
        if policy.is_admin(user_id):
            return head + t("gateway.whoami.tier_admin")
        # Non-admin: floor first (mirrors slash_access._ALWAYS_ALLOWED_FOR_USERS), then operator
        # additions, deduped in order.
        runnable = list(dict.fromkeys(["help", "whoami"] + sorted(policy.user_runnable_commands)))
        runnable_str = ", ".join(map(display_command, runnable)) if runnable else t("gateway.shared.none_marker")
        return head + t("gateway.whoami.tier_user", commands=runnable_str)

    async def _handle_kanban_command(self, event: MessageEvent) -> str:
        """Handle /kanban — delegate to the shared kanban CLI (DB work in a thread pool). Allowed
        while an agent runs: the board is profile-agnostic and never touches agent state."""
        from hermes_cli.config_backend import ConfigBackendUnavailable
        from hermes_cli.kanban import run_slash

        # Strip the leading "/kanban" (with or without slash), leaving args.
        text = (event.text or "").strip().lstrip("/")
        if text.startswith("kanban"):
            text = text[len("kanban"):].lstrip()
        requested_board = action = None
        tokens = iter(shlex.split(text) if text else [])
        for tok in tokens:  # leading --board/--board=<b> options, then the action verb
            if tok == "--board":
                requested_board = next(tokens, requested_board)
            elif tok.startswith("--board="):
                requested_board = tok.split("=", 1)[1]
            else:
                action = tok
                break
        # /kanban takes every option of the host CLI, and the central slash gate can expose it to
        # non-admins via user_allowed_commands: the forms that act on this machine stay with admins,
        # as /yolo and /approvals do at their side-effect boundary, and a reply attaches no file.
        host_paths = policy_for_runner_source(self, event.source).is_admin(event.source.user_id)
        try:
            output = await asyncio.to_thread(run_slash, text, host_paths=host_paths)
        except Exception as exc:  # pragma: no cover - defensive
            failure = t("gateway.kanban.error_prefix", error=exc)
            return failure if host_paths else TextReply(failure)

        # Auto-subscribe on create, parsing the task id from the CLI's standard success line
        # ("Created t_abcd  (ready, ...)"). With --json there is no such line, so a scripting user
        # gets no subscription and can call /kanban notify-subscribe explicitly.
        m = re.search(r"Created\s+(t_[0-9a-f]+)\b", output) if action == "create" and output else None
        if m:
            task_id = m.group(1)
            try:
                if await self._kanban_auto_subscribe(event, task_id, requested_board):
                    output = output.rstrip() + "\n" + t("gateway.kanban.subscribed_suffix", task_id=task_id)
            except (ConfigBackendUnavailable, Exception) as exc:
                logger.warning("kanban create auto-subscribe failed: %s", exc, exc_info=True)

        # Gateway messages have practical length caps; truncate long listings.
        if len(output) > 3800:
            output = output[:3800] + "\n" + t("gateway.kanban.truncated_suffix")
        output = output or t("gateway.kanban.no_output")
        return output if host_paths else TextReply(output)

    async def _kanban_auto_subscribe(self, event: MessageEvent, task_id: str, requested_board) -> bool:
        """Subscribe the event's chat to *task_id* notifications (notify+wake). False when the
        profile disables auto-subscription or the source has no platform/chat to route back to."""
        source = event.source

        def _field(name: str) -> Optional[str]:
            return str(getattr(source, name, "") or "") or None
        platform = getattr(source, "platform", None)
        platform_str = (platform.value if hasattr(platform, "value") else str(platform or "")).lower()
        chat_id, chat_type = _field("chat_id"), _field("chat_type")
        delivery_metadata = self._reply_metadata(event) or None
        if isinstance(delivery_metadata, dict) and chat_type:
            delivery_metadata.setdefault("chat_type", chat_type)
        if not (platform_str and chat_id):
            return False

        def _sub():
            from hermes_cli.config import load_config
            from hermes_cli import kanban_db_connect as _kbc
            from hermes_cli import kanban_db_notify as _kbn

            # Match kanban_create's opt-out. Read inside the worker so config
            # I/O stays off-loop; asyncio.to_thread carries the profile scope.
            if not cfg_get(load_config(), "kanban", "auto_subscribe_on_create", default=True):
                return False
            conn = _kbc.connect(board=requested_board)
            try:
                thread_id = _field("thread_id")
                if any(
                    sub["platform"] == platform_str
                    and sub["chat_id"] == chat_id
                    and (sub["thread_id"] or "") == (thread_id or "")
                    for sub in _kbn.list_notify_subs(conn, task_id)
                ):
                    # An idempotent create can run this path again. Keep the
                    # existing row's explicit delivery policy instead of
                    # overwriting it with the automatic notify+wake default.
                    return True
                _kbn.add_notify_sub(
                    conn, task_id=task_id, platform=platform_str, chat_id=chat_id, chat_type=chat_type,
                    thread_id=thread_id, user_id=_field("user_id"),
                    # Also persist the stable alt id (Signal UUID, Feishu union_id): build_session_key
                    # keys the participant on ``user_id_alt or user_id``, so a replayed wake rebuilds
                    # the same session key only when the alt id survives the round-trip.
                    user_id_alt=_field("user_id_alt"),
                    notifier_profile=_field("profile") or getattr(self, "_kanban_notifier_profile", None) or self._active_profile_name(),
                    # Subscribing from chat: deliver the passive message and wake the destination agent.
                    delivery_mode="notify+wake", delivery_metadata=delivery_metadata)
                return True
            finally:
                conn.close()
        return await asyncio.to_thread(_sub)

    def _snapshot_slash_confirm_ids(self, event: MessageEvent, *keys: str) -> dict[str, str]:
        """Capture live answerable confirmation IDs for *keys* before an await without clearing them."""
        from approval import slash_confirm

        seen = event._stop_revoked_confirm_keys
        refused = getattr(self, "_refused_slash_confirm", None)
        snap: dict[str, str] = {}
        for key in dict.fromkeys(k for k in keys if k and k not in seen):
            pending = slash_confirm.get_pending(key)
            if not pending:
                continue
            confirm_id = pending.get("confirm_id") or ""
            if not confirm_id or (callable(refused) and refused(event, key, confirm_id)):
                continue
            snap[key] = confirm_id
        return snap

    def _revoke_slash_confirm_for_stop(
        self,
        event: MessageEvent,
        *keys: str,
        expected_ids: dict[str, str] | None = None,
    ) -> bool:
        """Drop live pending slash confirmations for *keys* that *event*'s sender may answer.

        Each ``(event, key)`` pair is checked at most once so a second pass during the
        same ``/stop`` (after an await) cannot pop a replacement confirmation. When
        *expected_ids* is given, only clear confirmations still matching that pre-await snapshot.
        """
        from approval import slash_confirm

        seen = event._stop_revoked_confirm_keys
        revoked = False
        refused = getattr(self, "_refused_slash_confirm", None)
        for key in dict.fromkeys(k for k in keys if k and k not in seen):
            seen.add(key)
            if expected_ids is not None:
                confirm_id = expected_ids.get(key)
                if not confirm_id:
                    continue
            else:
                pending = slash_confirm.get_pending(key)
                if not pending:
                    continue
                confirm_id = pending.get("confirm_id")
                if callable(refused) and refused(event, key, confirm_id or ""):
                    continue
            if slash_confirm.clear(key, confirm_id=confirm_id):
                revoked = True
        return revoked

    async def _handle_stop_command(self, event: MessageEvent) -> str | EphemeralReply:
        """Handle /stop command - interrupt a running agent.  A truly hung agent (blocked thread
        never checking _interrupt_requested) is caught by the early intercept in _handle_message();
        this handler runs via normal dispatch or as a fallback, and force-cleans the session lock in
        all cases.  The session is preserved so the user can continue.  The background processes this
        chat's session started are killed too (never another chat's: ``gateway/stop_processes.py``)."""
        event.accept_interrupt()  # past admission and slash access: the adapter may cancel the turn
        from gateway.run import _AGENT_PENDING_SENTINEL, _INTERRUPT_REASON_STOP
        from gateway.stop_processes import chat_process_ids, runs_a_stop_may_end, stop_chat_processes, stopped_reply
        source = event.source
        initial_key = self._session_key_for_source(source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        initial_run_key = chat_running_key(self, initial_key)
        pre_keys = [initial_key, initial_run_key]
        deferred_fallback_ids: dict[str, str] = {}
        pre_fallback = self._chat_scoped_run_keys(source, runs_a_stop_may_end(self, event, self._same_chat_runs(source, initial_key)))  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        # Snapshot answerable confirmation IDs, pre-existing idle resume targets, and live fallback
        # run identities before the first await so a later replacement or shutdown mark is never hit.
        pre_confirm_ids = self._snapshot_slash_confirm_ids(event, *pre_keys, *pre_fallback)
        pre_idle_targets = self._snapshot_stop_durable_targets(*pre_keys)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        initial_fallback_runs = {
            k: (ag, getattr(ag, "session_id", None))
            for k in pre_fallback
            if (ag := self._running_agents.get(k)) is not None  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        }
        if pre_fallback and await self._authorize_source_prepared(source):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            if not self._running_agents.get(initial_run_key):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                pre_keys.extend(pre_fallback)
            else:
                deferred_fallback_ids = {
                    k: v for k, v in pre_confirm_ids.items() if k in pre_fallback and k not in pre_keys
                }
        revoked = self._revoke_slash_confirm_for_stop(event, *pre_keys, expected_ids=pre_confirm_ids)
        session_entry = await self.async_session_store.get_or_create_session(source)
        session_key = session_entry.session_key
        # A turn the app started while the chat was elsewhere still runs on its own key (/resume).
        run_key = chat_running_key(self, session_key, session_entry)
        processes = chat_process_ids(  # before any yield: a later turn's stay
            {session_key, run_key}, (getattr(session_entry, "session_id", None),
                                     getattr(self._running_agents.get(run_key), "session_id", None)))
        await self._hm_stop_owner_turn(session_key, arrival=getattr(event, '_relay_arrival', None))

        async def _stop(key: str, invalidation_reason: str) -> None:
            await self._interrupt_and_clear_session(
                key, source, interrupt_reason=_INTERRUPT_REASON_STOP,
                invalidation_reason=invalidation_reason)
        agent = self._running_agents.get(run_key)
        if agent is _AGENT_PENDING_SENTINEL:  # force-clean the sentinel so the session is unlocked
            process_kill = self._schedule_chat_process_stop(processes)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            await _stop(run_key, "stop_command_pending")
            logger.info("STOP (pending) for session %s — sentinel cleared", run_key)
            return stopped_reply("gateway.stop.stopped_pending", await process_kill if process_kill else 0)
        if agent:  # force-clean the session lock so a truly hung agent doesn't keep it forever
            process_kill = self._schedule_chat_process_stop(processes)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            await _stop(run_key, "stop_command_handler")
            return stopped_reply("gateway.stop.stopped", await process_kill if process_kill else 0)

        # No run under the caller's own key: a live turn in THIS chat may still carry a differently
        # shaped key. One scan feeds both tiers; the chat tier is a superset of the thread-sibling
        # tier (a sibling needs the caller's own thread slot, which satisfies the chat predicate), so
        # it is the set to act on — acting on the sibling subset alone would reply "Stopped" while a
        # same-thread run under a differently shaped key kept going. See `_chat_scoped_run_keys` for
        # the shapes and isolation bounds; both tiers are authorization-gated.
        runs = runs_a_stop_may_end(self, event, self._same_chat_runs(source, session_key))
        sibling_keys = self._sibling_thread_run_keys(source, runs)
        fallback_keys = self._chat_scoped_run_keys(source, runs)
        # Reason is per-stop, not per-key: a stop that only ever had thread siblings keeps its own
        # label for hook consumers, anything wider is a chat-scope stop.
        reason = (
            "stop_command_thread_sibling"
            if fallback_keys == sibling_keys
            else "stop_command_chat_scope"
        )
        expected_fallback = {
            k: initial_fallback_runs[k] if k in initial_fallback_runs else (ag, getattr(ag, "session_id", None))
            for k in fallback_keys
            if k in initial_fallback_runs or (ag := self._running_agents.get(k)) is not None  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        }
        if fallback_keys and await self._authorize_source_prepared(source):  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            def _still_same_run(k: str) -> bool:
                exp = expected_fallback.get(k)
                cur = self._running_agents.get(k)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                return exp is not None and cur is exp[0] and getattr(cur, "session_id", None) == exp[1]

            live_keys = [k for k in fallback_keys if _still_same_run(k)]
        else:
            live_keys = []
        if live_keys:
            if deferred_fallback_ids:
                self._revoke_slash_confirm_for_stop(event, *live_keys, expected_ids=deferred_fallback_ids)
            processes |= chat_process_ids(live_keys)  # their runs are live: no later turn holds them
            process_kill = self._schedule_chat_process_stop(processes)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            # Re-verify _still_same_run right before each _stop (protecting replacements) while
            # deferring bounded durable-cleanup waits until all fallback keys are interrupted.
            from gateway.run_agent_cache import _defer_stop_durable_cleanups
            deferred_cleanups: list = []
            defer_token = _defer_stop_durable_cleanups.set(deferred_cleanups)
            stopped_keys: list[str] = []
            try:
                for fallback_key in live_keys:
                    if not _still_same_run(fallback_key):
                        continue
                    await _stop(fallback_key, reason)
                    stopped_keys.append(fallback_key)
            finally:
                _defer_stop_durable_cleanups.reset(defer_token)
            if deferred_cleanups:
                await self._await_stop_durable_targets(deferred_cleanups)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            if stopped_keys:
                logger.info("STOP (%s) by %s — interrupted %d run(s): %s",
                            reason, session_key, len(stopped_keys), ", ".join(stopped_keys))
                return stopped_reply("gateway.stop.stopped", await process_kill if process_kill else 0)

        # Interrupt background delegations and schedule durable cleanup synchronously, then
        # terminate snapshotted chat processes BEFORE awaiting durable cleanup so cancelling
        # idle /stop while SQLite is stalled never leaves delegations or processes alive.
        from agent.subagents.background import interrupt_for_session
        interrupted = interrupt_for_session(session_key=session_key, reason="stop_command",
                                            parent_session_id=str(getattr(session_entry, "session_id", "") or ""))
        # Idle /stop clears only pre-await armed resume_pending targets on this route (never an
        # active_turn_token that may still protect an undelivered reply handed off to delivery).
        idle_targets = [t for t in pre_idle_targets if t.session_key in {session_key, run_key}]
        scheduled_idle = self._schedule_stop_durable_targets(idle_targets)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        killed = await stop_chat_processes(processes)
        await self._await_stop_durable_targets(scheduled_idle)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if killed or interrupted or revoked:
            return stopped_reply("gateway.stop.stopped", killed)
        # A platform status indicator can still be stuck —
        # e.g. Slack's persistent assistant.threads.setStatus survives a gateway restart or a turn
        # that died without a final send.
        # Best-effort clear so /stop always dismisses a phantom "is thinking...". See #32295.
        adapter = getattr(self, "adapters", {}).get(source.platform)
        try:
            if adapter and hasattr(adapter, "_stop_typing_with_metadata"):
                await adapter._stop_typing_with_metadata(source.chat_id, self._reply_metadata(event))
        except Exception:
            logger.debug("Failed to clear typing on /stop with no active agent", exc_info=True)
        return t("gateway.stop.no_active")

    async def _handle_platform_command(self, event: MessageEvent) -> str:
        """Handle ``/platforms [list|pause|resume <name>]`` — status (bare or ``list``), and manual
        control of failed/paused adapters (pause stops the reconnect watcher; resume re-queues)."""
        # Strip the leading "/platforms" (or "/PLATFORMS") token if present
        parts = (getattr(event, "content", "") or "").strip().split(maxsplit=2)
        if parts and parts[0].lower().lstrip("/").startswith("platform"):
            parts = parts[1:]
        action = (parts[0] if parts else "list").lower()
        target = parts[1].lower() if len(parts) > 1 else ""
        failed = getattr(self, "_failed_platforms", {}) or {}
        if action == "list":
            connected = ", ".join(sorted(p.value for p in self.adapters)) or t("gateway.shared.none_marker")
            lines = [t("gateway.platform.header"), t("gateway.platform.connected", platforms=connected)]
            for p, info in failed.items():
                if info.get("paused"):
                    reason = info.get("pause_reason") or t("gateway.platform.reason_default")
                    lines.append(t("gateway.platform.item_paused", name=p.value, reason=reason))
                else:
                    lines.append(t("gateway.platform.item_retrying", name=p.value, attempts=info.get("attempts", 0)))
            return "\n".join(lines + ([] if failed else [t("gateway.platform.none_failed")]))
        if action not in {"pause", "resume"}:
            return t("gateway.platform.usage")
        if not target:
            return t("gateway.platform.usage_action", action=action)
        # Resolve platform name (case-insensitive, value match)
        platform = next((p for p in Platform.__members__.values() if p.value.lower() == target), None)
        if platform is None:
            return t("gateway.platform.unknown", name=target)
        name = platform.value
        queued = platform in failed
        paused = queued and bool(failed[platform].get("paused"))
        if action == "pause":
            if not queued:
                return t("gateway.platform.not_queued_pause", name=name)
            if paused:
                return t("gateway.platform.already_paused", name=name)
            self._pause_failed_platform(platform, reason=t("gateway.platform.reason_manual"))
            return t("gateway.platform.paused", name=name)
        if not queued:
            return t("gateway.platform.not_queued_resume", name=name)
        if not paused:
            return t("gateway.platform.already_retrying", name=name)
        self._resume_paused_platform(platform)
        return t("gateway.platform.resumed", name=name)

    async def _handle_restart_command(self, event: MessageEvent) -> str | EphemeralReply | None:
        """Handle /restart command - drain active work, then restart the gateway."""
        from gateway.run import _hermes_home
        # Idempotency check: if the previous gateway process recorded this same /restart (platform +
        # update_id) and we see it *again*, it's a redelivery from PTB's graceful-shutdown get_updates
        # ACK failing on the way out. Ignoring it prevents a loop where every fresh gateway re-restarts.
        if self._is_stale_restart_redelivery(event):
            src = event.source
            logger.info("Ignoring redelivered /restart (platform=%s, update_id=%s) — "
                        "already processed by a previous gateway instance.",
                        src.platform.value if src and src.platform else "?",
                        event.platform_update_id)
            return ""
        if self._restart_requested or self._draining:
            count = self._running_agent_count()
            return t("gateway.draining", count=count) if count else EphemeralReply(t("gateway.restart.in_progress"))

        # A service manager restarts us; everything else needs a detached helper. Verify that a
        # runnable copy of Hermes exists BEFORE any observable step: a Microsoft Store (MSIX)
        # update deletes the versioned package folder (and its python.exe) while this gateway
        # keeps serving. ACKing and stopping first would leave nothing to respawn it — fail
        # closed here and keep the gateway up instead.
        from gateway.restart import is_container_restart_context, is_gateway_supervisor_process
        via_service = is_gateway_supervisor_process() or is_container_restart_context()
        if not via_service:
            # Bound before the probe: if the probe's own import is what fails (the package was
            # replaced on disk), the refusal below still has its message.
            refusal = None
            try:
                from gateway.restart_launch import plan_detached_restart, restart_abort_message
                from gateway.run import _resolve_hermes_bin
                refusal = restart_abort_message
                viable = plan_detached_restart(
                    _resolve_hermes_bin(), windows=sys.platform == "win32")
            except Exception:
                logger.warning("Could not verify a detached restart command for /restart", exc_info=True)
                viable = None
            if viable is None:
                logger.warning(
                    "Aborted /restart: no live Hermes interpreter or launcher is reachable (the "
                    "install was likely updated or moved while the gateway was running); the "
                    "gateway keeps running")
                if refusal is None:
                    return ("⚠️ /restart was not started: this install could not verify a working "
                            "copy of Hermes to relaunch itself with. The gateway is still up and "
                            "serving.")
                return refusal()

        async def _write_marker(name: str, build, label: str) -> None:
            try:
                await asyncio.to_thread(atomic_json_write, _hermes_home / name, build(), indent=None)
            except Exception as e:
                logger.debug("Failed to write restart %s: %s", label, e)

        def _notify_payload() -> dict:
            data = _restart_notify_payload(event)
            mid = str(event.message_id) if event.message_id is not None else event.source.message_id
            try:
                self._restart_command_source = dataclasses.replace(event.source, message_id=mid)
            except Exception:
                self._restart_command_source = event.source
            return data

        def _dedup_payload() -> dict:
            from gateway.session_identity import transport_profile_of

            # Scope the update counter to the bot that received /restart, even if its
            # session executes in a different (or shared) runtime profile.
            data = {"platform": event.source.platform.value if event.source.platform else None,
                    "requested_at": time.time()}
            transport_profile = transport_profile_of(event.source)
            if transport_profile is not None:
                data["transport_profile"] = transport_profile
            if event.platform_update_id is not None:
                data["update_id"] = event.platform_update_id
            return data

        # Save the requester's routing info so the new gateway process can notify them once back.
        await _write_marker(".restart_notify.json", _notify_payload, "notify file")
        # Record the triggering platform + update_id in a dedicated dedup marker. Unlike
        # .restart_notify.json (unlinked once the new gateway sends its notification) this persists
        # so a delayed Telegram redelivery is still detectable. Overwritten on every /restart.
        await _write_marker(".restart_last_processed.json", _dedup_payload, "dedup marker")
        active_agents = self._running_agent_count()
        # Idle: teardown is immediate and a RETURNED ack raced the adapter disconnect (lost on a real
        # Bot API round trip, #65057), so deliver it first. Draining: the drain waits, the reply lands.
        from gateway.restart_ack import send_restart_ack
        ack = t("gateway.draining", count=active_agents) if active_agents else EphemeralReply(t("gateway.restart.restarting"))
        sent = not active_agents and await send_restart_ack(self, self._delivery_adapter_for(event.source), event, ack)
        # Under a service manager (systemd/launchd) or Docker/Podman, exit 75 so the supervisor /
        # restart policy restarts us — the detached helper is not used there.
        self.request_restart(detached=not via_service, via_service=via_service)
        return None if sent else ack

    async def _handle_autoprune_command(self, event: MessageEvent) -> str:
        """Handle /autoprune — the low-disk auto-prune decision (same text as the CLI)."""
        from hermes_cli.prune_advisor import answered
        reply = _execute("autoprune", args=event.get_command_args()).text
        if event.get_command_args().strip() and answered():  # a failed save or `status` keeps it
            from gateway.run_housekeeping_disk import clear_local_auto_prune_notice
            clear_local_auto_prune_notice(self, event.source)
        return reply

    async def _handle_version_command(self, event: MessageEvent) -> str:
        """Handle /version — show the running Hermes Agent version."""
        return _execute("version").text

    def _catalog_options(self, event: MessageEvent) -> dict:
        """``allowed_commands`` for /help and /commands when the caller is a gated non-admin:
        the slash-access floor + ``user_allowed_commands`` (mirrors /whoami), so the catalog
        never advertises commands ``_check_slash_access`` would refuse. Admins / ungated -> {}."""
        from gateway.slash_access import policy_for_runner_source
        source = event.source
        # Partially-constructed runners (``GatewayRunner.__new__`` in tests) have no ``config``;
        # policy_for_source treats None as ungated.
        policy = policy_for_runner_source(self, source)
        if policy.enabled and not policy.is_admin(source.user_id if source else None):
            return {"allowed_commands": {"help", "whoami", *policy.user_runnable_commands}}
        return {}

    async def _handle_help_command(self, event: MessageEvent) -> str:
        """Handle /help — list available commands; ``/help <page>`` is the paginated full list.
        A ``TextReply``, like the other skill lists: a file named in a description is not sent."""
        args = event.get_command_args().strip()
        # A page is the full listing, its own ``help-pages`` permission; without it the one-page help.
        paged = args.isdigit() and not self._check_slash_access(event.source, "help-pages")
        page_size = 15 if event.source.platform == Platform.TELEGRAM else 20  # Telegram messages are shorter
        options = {"page_size": page_size, **self._catalog_options(event)}
        return TextReply(self._telegramized_command_reply(
            event, _execute("help", args=args if paged else "", options=options).text))

    async def _handle_set_home_command(self, event: MessageEvent) -> str:
        """Handle /sethome command -- set the current chat as the platform's home channel."""
        from gateway.run import _home_target_env_var, _home_thread_env_var
        source = event.source
        platform_name = source.platform.value if source.platform else "unknown"
        chat_id = source.chat_id
        chat_name = source.chat_name or chat_id
        if source.platform is None:
            return t("gateway.set_home.save_failed", error=t("gateway.set_home.err_missing_platform"))
        via_relay = getattr(source, "delivered_via_upstream_relay", False) is True
        if via_relay:
            adapter_for_source = getattr(self, "_intake_adapter_for", None)
            relay_adapter = adapter_for_source(source) if callable(adapter_for_source) else None
            fronts_platform = getattr(relay_adapter, "fronts_platform", None)
            if (source.platform in {None, Platform.LOCAL, Platform.RELAY}
                    or not getattr(source, "user_id", None)
                    or not callable(fronts_platform) or not fronts_platform(source.platform)):
                return t("gateway.set_home.save_failed", error=t("gateway.set_home.err_relay_unauthenticated"))
        thread_id = _home_thread_from_source(source)
        home = HomeChannel(
            platform=source.platform, chat_id=str(chat_id), name=chat_name, thread_id=thread_id,
            user_id=str(source.user_id) if getattr(source, "user_id", None) else None,
            scope_id=str(source.scope_id) if getattr(source, "scope_id", None) else None)
        # config.yaml is canonical because it can persist the authenticated logical-target
        # provenance required by Relay after a restart.
        try:
            persist_home_channel(home, enabled_if_new=not via_relay)
        except Exception as e:
            return t("gateway.set_home.save_failed", error=e)
        # Preserve legacy home env vars for existing cron/setup consumers.
        try:
            from hermes_cli.config import save_env_value
            save_env_value(_home_target_env_var(platform_name), str(chat_id))
            save_env_value(_home_thread_env_var(platform_name), str(thread_id or ""))
        except Exception as e:
            logger.warning("Home config saved but legacy env persistence failed: %s", e)
        # Keep the running gateway config in sync too. The pre-restart notification path reads
        # self.config before the process reloads config.
        platform_config = self.config.platforms.setdefault(source.platform, PlatformConfig(enabled=not via_relay))
        platform_config.home_channel = home
        return t("gateway.set_home.success", name=chat_name, chat_id=chat_id)

    async def _handle_mute_command(self, event: MessageEvent) -> str:
        """Handle /mute — a harness-level toggle that silences this chat.

        While muted, the gateway drops this chat's inbound conversational messages
        deterministically (no agent turn, no tokens, no reply); slash commands always
        pierce it. A bare ``/mute`` toggles; ``/mute 30m|2h|1d`` (bare number =
        minutes) mutes for that long, replacing any current mute.
        """
        key, arrived = self._voice_key_for_source(event.source), event._received_at
        arg = event.get_command_args().strip().lower()
        self._flush_chat_text_batch(event, key)

        if not arg and clear_chat_mute(key, at=arrived):
            return t("gateway.mute.unmuted")

        ok, duration_seconds = parse_mute_duration(arg)
        if not ok:
            return t("gateway.mute.usage")

        entry = set_chat_mute(key, duration_seconds, at=arrived)
        if duration_seconds is not None:
            return t("gateway.mute.muted_timed", remaining=format_remaining(entry))
        return t("gateway.mute.muted_indefinite")

    def _flush_chat_text_batch(self, event: MessageEvent, mute_key: str) -> None:
        """A text batch never spans a ``/mute`` toggle: the chat's text still waiting for its quiet
        period (Telegram runs a command at once) is dispatched now, on its own, and judged by when
        it arrived; text after the toggle starts a new batch. Batches are per sender, so every
        batch whose held text belongs to this (bot, chat) is flushed, each as its own dispatch."""
        adapter = self._intake_adapter_for(event.source)
        if not isinstance(adapter, BasePlatformAdapter):
            return
        # The adapter takes each batch synchronously (later text starts a new one) and owns its
        # dispatch; it runs as a task so a per-chat guard /mute itself holds cannot deadlock it.
        for batch_key, held in list(adapter._pending_text_batches.items()):
            if self._voice_key_for_source(held.source) != mute_key:  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                continue
            task = asyncio.ensure_future(adapter._flush_text_batch_now(batch_key))
            adapter._background_tasks.add(task)
            task.add_done_callback(adapter._background_tasks.discard)

    def _mute_drops(self, event: MessageEvent) -> bool:
        """True when ``/mute`` silences *event*: a person's ordinary message that arrived while its
        (bot, chat) pair was muted. A turn the session FIFO admitted is never re-judged: it passed
        this gate when offered (direct adapters here, relay at producer admission) or a slash
        command produced it."""
        from gateway.session_ingress import executing_admission
        if executing_admission.get() or not any_mutes():
            return False
        # The voice-mode key: mute, like voice, belongs to the bot that received the chat.
        return event_muted(event, self._voice_key_for_source(event.source))

    async def _handle_voice_command(self, event: MessageEvent) -> str:
        """Handle /voice [on|off|tts|channel|leave|status] command."""
        args = event.get_command_args().strip().lower()
        chat_id = event.source.chat_id
        # Voice state belongs to the (bot, chat) pair: resolve the adapter that received the
        # command and key the mode by its owning profile so two multiplexed bots in one chat keep
        # independent /voice state.
        # See #75198.
        voice_key = self._voice_key_for_source(event.source)
        adapter = self._delivery_adapter_for(event.source)

        def _set_mode(mode: str) -> None:
            self._voice_mode[voice_key] = mode
            self._save_voice_modes()
            from gateway.session_config import local_voice_transition
            local_voice_transition(event.source, mode)
            if not adapter:
                return
            if mode == "off":
                self._set_adapter_auto_tts_disabled(adapter, chat_id, disabled=True)
            else:
                self._set_adapter_auto_tts_enabled(adapter, chat_id, enabled=True)

        if args in _VOICE_MODE_BY_ARG:
            mode, reply_key = _VOICE_MODE_BY_ARG[args]
            _set_mode(mode)
            return t(reply_key)
        if args in {"channel", "join"}:
            return await self._handle_voice_channel_join(event)
        if args == "leave":
            return await self._handle_voice_channel_leave(event)
        if args == "status":
            mode = self._voice_mode.get(voice_key, "off")
            label = t(f"gateway.voice.label_{mode}") if mode in ("off", "voice_only", "all") else mode
            lines = [t("gateway.voice.status_mode", label=label)]
            guild_id = self._get_guild_id(event)  # append voice channel info if connected
            info = adapter.get_voice_channel_info(guild_id) if guild_id and hasattr(adapter, "get_voice_channel_info") else None
            if info:
                lines += [t("gateway.voice.status_channel", channel=info['channel_name']),
                          t("gateway.voice.status_participants", count=info['member_count'])]
                for m in info["members"]:
                    status = t("gateway.voice.speaking") if m.get("is_speaking") else ""
                    lines.append(t("gateway.voice.status_member", name=m['display_name'], status=status))
            # Off-loop: the probe can install the audio extra (blocking pm sync).
            lines += await asyncio.to_thread(_local_audio_status_lines, event.source)
            return "\n".join(lines)

        # Toggle: off → on, on/all → off
        turning_on = self._voice_mode.get(voice_key, "off") == "off"
        _set_mode("voice_only" if turning_on else "off")
        toggle_line = t("gateway.voice.enabled_short" if turning_on else "gateway.voice.disabled_short")
        # Bare /voice still toggles, but append an explainer so users discover the on/off/tts/status
        # subcommands (and, on Discord, live voice-channel join/leave). Toggle result shows first.
        supports_voice_channels = adapter is not None and hasattr(adapter, "join_voice_channel")
        channels = t("gateway.voice.help_channels") if supports_voice_channels else ""
        return t("gateway.voice.help", toggle=toggle_line, channels=channels)

    async def _handle_rollback_command(self, event: MessageEvent) -> str:
        """Handle /rollback command — list or restore filesystem checkpoints."""
        from agent.checkpoints.manager import format_checkpoint_list
        mgr = self._checkpoint_manager(event.source)
        if mgr is None:
            return t("gateway.rollback.not_enabled")
        cwd = self._terminal_cwd()
        # --all / --force: classic full restore, overwriting user edits too.
        tokens = event.get_command_args().strip().split()
        restore_all = any(tok.lower() in ("--all", "--force") for tok in tokens)
        arg = " ".join(tok for tok in tokens if tok.lower() not in ("--all", "--force"))
        # Container-backed session: host checkpoints belong to another tree, so a restore is
        # refused; the bare listing stays visible, prefixed with the reason (same as the CLI).
        reason = mgr.unsupported_backend_reason()
        if reason and arg:
            return reason
        checkpoints = mgr.list_checkpoints(cwd)
        if not arg:
            listing = format_checkpoint_list(checkpoints, cwd)
            return f"{reason}\n{listing}" if reason else listing
        if not checkpoints:
            return t("gateway.rollback.none_found", cwd=cwd)

        # Restore by number or hash (a short hash can be all digits)
        from agent.checkpoints.refs import resolve_checkpoint_ref
        try:
            target_hash = resolve_checkpoint_ref(checkpoints, arg)
        except ValueError:
            return t("gateway.rollback.invalid_number", max=len(checkpoints))
        result = mgr.restore(cwd, target_hash, safe=not restore_all)
        if not result["success"]:
            return t("gateway.rollback.restore_failed", error=result["error"])
        msg = t("gateway.rollback.restored", hash=result["restored_to"], reason=result["reason"])
        for result_key, i18n_key in _ROLLBACK_SKIP_LINES:
            files = result.get(result_key) or []
            if files:
                more = f" (+{len(files) - 5})" if len(files) > 5 else ""
                msg += "\n" + t(i18n_key, files=", ".join(files[:5]) + more)
        return msg

    async def _handle_diff_command(self, event: MessageEvent) -> str:
        """Handle /diff — show git changes in the working directory.  Diff body is truncated hard
        here (chat is not a pager); platform senders clamp further."""
        args = [a.lower() for a in event.get_command_args().strip().split()]
        stat_only = bool({"--stat", "stat"} & set(args))
        mode = "working"
        for low in args:
            mode = _DIFF_MODE_BY_ARG.get(low, mode)
        cwd = self._terminal_cwd()
        if mode == "session":
            # Cumulative checkpoint-baseline diff.
            mgr = self._checkpoint_manager(event.source)
            if mgr is None:
                return t("gateway.diff.not_enabled")
            if reason := mgr.unsupported_backend_reason():  # host baseline is not this session's tree
                return reason
            result = await asyncio.to_thread(mgr.session_diff, cwd)
        else:
            from hermes_cli.working_diff import collect_working_diff
            result = await asyncio.to_thread(collect_working_diff, cwd, mode)
        if not result.get("success"):
            return t("gateway.diff.failed", error=result.get("error") or t("gateway.diff.err_default"))
        return self._render_diff_result(result, stat_only)

    def _render_diff_result(self, result: dict, stat_only: bool) -> str:
        """Render a working/session diff result: stat block, untracked list, fenced (truncated) diff."""
        stat = result.get("stat", "")
        diff = result.get("diff", "")
        untracked = result.get("untracked", [])
        staged_stat, staged_diff = result.get("staged_stat", ""), result.get("staged_diff", "")
        if result.get("empty") or (not stat and not diff and not untracked and not staged_stat):
            return t("gateway.diff.no_changes")
        out: list[str] = []
        if staged_stat:  # the working-mode view's staged section, then label the rest as unstaged
            out.append(f"**{t('cli.commands.diff.label_staged')}:**\n```\n{staged_stat}\n```")
            if not stat_only and staged_diff:
                out.append(self._fenced_truncated_diff(staged_diff))
        if stat:
            label = f"**{t('cli.commands.diff.label_working')}:**\n" if staged_stat else ""
            out.append(f"{label}```\n{stat}\n```")
        if untracked:
            shown = "\n".join(f"+ {rel}" for rel in untracked[:15])
            more = t("gateway.diff.more_untracked", count=len(untracked) - 15) if len(untracked) > 15 else ""
            out.append(f"{t('gateway.diff.untracked_label')}\n```\n{shown}{more}\n```")
        if not stat_only and diff:
            out.append(self._fenced_truncated_diff(diff))
        return "\n\n".join(out)

    @staticmethod
    def _fenced_truncated_diff(diff: str, max_lines: int = 60, max_chars: int = 3000) -> str:
        """Fence a diff body, truncating to messaging-friendly size."""
        diff_lines = diff.splitlines()
        truncated = len(diff_lines) > max_lines
        if truncated:
            diff = "\n".join(diff_lines[:max_lines])
        if len(diff) > max_chars:
            diff = diff[:max_chars]
            truncated = True
        note = ""
        if truncated:
            note = t("gateway.diff.truncated_note", lines=len(diff_lines))
        return f"```diff\n{diff}{note}\n```"

    def _track_background_task(self, coro) -> asyncio.Task:
        """Fire-and-forget *coro*, keeping a strong ref in ``_background_tasks`` until it finishes."""
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    async def _handle_background_command(self, event: MessageEvent) -> str:
        """Handle /bg <prompt> — run a prompt in a background thread with its own session; the
        result is sent to the same chat without touching the active session's history."""
        prompt = event.get_command_args().strip()
        # Only the sender's own voice note can be the prompt, never a recording they replied to.
        spoken = [path for path in self._pending_event_audio_paths(event)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                  if event.media_origin.get(path) != "quoted"]
        if not prompt and not spoken:
            return t("gateway.background.usage")
        task_id = f"bg_{datetime.now().strftime('%H%M%S')}_{os.urandom(3).hex()}"
        task = self._track_background_task(self._run_background_task(
            prompt, event.source, task_id, event_message_id=self._reply_anchor_for_event(event),
            event=event))  # its attachments: a voice note alone can be the prompt
        record_bg_run(self, task, task_id, self._session_key_for_source(event.source))  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        return t("gateway.background.started", task_id=task_id,
                 preview=_preview(event.source.platform, prompt or t("gateway.background.voice_prompt")))

    async def _handle_btw_command(self, event: MessageEvent) -> str:
        """Handle /btw <question> — one-shot auxiliary LLM call on a transcript snapshot; live history
        is never touched (alternation + prompt cache intact, current turn keeps running). Unlike /bg,
        which spawns a fresh contextless session."""
        question = event.get_command_args().strip()
        if not question:
            return t("gateway.btw.usage")
        source = event.source
        session_entry = await self.async_session_store.get_or_create_session(source)
        try:
            history = await self.async_session_store.load_transcript(session_entry.session_id)
        except TranscriptReadError:
            return history_unreadable()
        if not history:
            return t("gateway.btw.no_history")
        try:
            model, rt = self._resolve_session_agent_runtime(source=source)
        except Exception:
            model, rt = None, {}
        if not rt.get("api_key"):
            return t("gateway.btw.no_provider")
        main_runtime = {
            "model": model,
            **{k: rt.get(k) for k in ("provider", "base_url", "api_key", "api_mode")},
            "session_id": session_entry.session_id,
        }
        history_snapshot = list(history)
        # Prefer the cache-parity fork when a live cached AIAgent exists: it replays the snapshot
        # against the warm provider prefix cache, giving FULL context at cache-read prices. With no
        # cached agent the cache is cold anyway — answer_side_question's digest fallback handles it.
        try:
            parent_agent = self._cached_agent_for(self._session_key_for_source(source))
        except Exception:
            parent_agent = None
        _thread_metadata = self._reply_metadata(event)
        adapter = self._delivery_adapter_for(source)
        preview = _preview(source.platform, question)

        async def _run_side_question() -> None:
            from agent.side_question import answer_side_question
            from gateway.run import _sanitize_gateway_final_response
            try:
                answer = await asyncio.to_thread(
                    answer_side_question, question, history_snapshot,
                    parent_agent=parent_agent, main_runtime=main_runtime)
                reply = t("gateway.btw.answer", preview=preview, answer=answer or "")
            except Exception as e:
                logger.warning("/btw side question failed: %s", e)
                # Before the header goes on: a provider error is recognised by how its text starts.
                reply = t("gateway.btw.failed", preview=preview,
                          error=_sanitize_gateway_final_response(source.platform, str(e)))
            if adapter is not None:
                await adapter.send(source.chat_id, _sanitize_gateway_final_response(source.platform, reply),
                                   metadata=_thread_metadata)

        task = self._track_background_task(_run_side_question())
        record_job(task, session_entry.session_key)
        return t("gateway.btw.started", preview=preview)

    async def _handle_memory_command(self, event: MessageEvent) -> str:
        """Handle /memory — review pending memory writes + toggle the approval gate. Entries are small
        enough to review inline, so the full flow works on every platform."""
        from hermes_cli.write_approval_commands import handle_pending_subcommand
        from approval import write_approval as wa
        from tools.memory_tool import load_on_disk_store
        # Apply approved writes against a fresh on-disk store (the gateway has no long-lived agent;
        # the store persists to the same MEMORY/USER.md and honors the configured char limits).
        out = handle_pending_subcommand(
            wa.MEMORY, event.get_command_args().strip().split(), memory_store=load_on_disk_store(),
            set_mode_fn=self._write_approval_setter("memory", event))
        return out if out is not None else t("gateway.memory.unknown_subcommand")

    async def _handle_skills_command(self, event: MessageEvent) -> str:
        """Handle /skills on the gateway — pending skill-write review only (hub stays CLI-only). Gated
        by ``skills.write_approval`` but still answers when staged writes exist after the gate is off
        (never stranded). ``diff`` is truncated for chat."""
        from hermes_cli.write_approval_commands import handle_pending_subcommand
        from approval import write_approval as wa
        args = event.get_command_args().strip().split()
        sub = args[0].lower() if args else ""
        gate_off = not wa.write_approval_enabled(wa.SKILLS) and sub not in {"approval", "mode"}
        if gate_off and wa.pending_count(wa.SKILLS) == 0:
            return t("gateway.skills.gate_off")
        out = handle_pending_subcommand(
            wa.SKILLS, args, set_mode_fn=self._write_approval_setter("skills", event))
        if out is None:
            return t("gateway.skills.unknown_subcommand")

        # Chat bubbles can't hold a full skill diff — truncate and point at the pending JSON file
        # (NOT `hermes skills diff <name>`, which diffs a bundled skill against its stock version).
        if sub == "diff" and len(out) > 3000:
            pending_id = args[1] if len(args) > 1 else "<id>"
            out = out[:3000] + t("gateway.skills.diff_truncated", pending_id=pending_id)
        return out

    async def _handle_approvals_command(self, event: MessageEvent) -> str:
        """Show or persist the profile-wide dangerous-command approval mode."""
        from gateway.slash_access import policy_for_runner_source
        from hermes_cli.approval_mode import run_approval_mode_command
        requested = event.get_command_args().strip() or None
        # Under approval delegation a requester must not weaken the profile's
        # approval policy: profile-wide mode changes (manual|smart|off) are
        # limited to configured delegation admins. /approvals (status) and
        # preapproved-only (per-chat, stricter) stay available.
        if requested and requested.strip().lower() != "preapproved":
            from gateway.approval_delegation import delegation_bypass_refusal
            if (refusal := delegation_bypass_refusal(event.source)) is not None:
                return refusal
        # This mutates profile-wide security policy. The central slash gate can allow selected
        # commands to non-admin users, so enforce admin again at this side-effect boundary.
        # Unconfigured policies remain unrestricted.
        policy = policy_for_runner_source(self, event.source)
        if requested and not policy.is_admin(event.source.user_id):
            return t("gateway.approvals.admin_only")
        # Approval checks load config dynamically; do not evict the cached agent or alter its
        # system prompt/tool schema (prompt-cache prefix is sacred).
        session_key = self._session_key_for_source(event.source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if (requested or "").strip().lower() == "preapproved":
            await self._restore_route_yolo(event, session_key)
        return run_approval_mode_command(requested, session_key=session_key).message

    async def _restore_route_yolo(self, event: MessageEvent, session_key: str) -> None:
        """Arm the route's bypass as its next turn would (the persisted ``/yolo``, else the ``--yolo``
        launch policy), so a check made between turns sees the bypass that turn will run under."""
        from approval.yolo import restore_gateway_yolo
        from gateway.session_policy import policy_for_source
        # async_session_store wraps session_store, so the store is what is checked: a facade over None
        # would only fail on the call.
        store = getattr(self, "session_store", None)
        entry = None if store is None else await self.async_session_store.lookup_by_session_key(session_key)
        policy = policy_for_source(self, event.source)
        restore_gateway_yolo(session_key, getattr(entry, "yolo", None), launch=bool(policy is not None and policy.yolo))

    async def _handle_yolo_command(self, event: MessageEvent) -> str | EphemeralReply:
        """Handle /yolo — toggle dangerous command approval bypass for this session only. The flag is
        persisted on the routing entry so it survives a gateway restart."""
        from approval.gate import is_session_yolo_enabled
        from approval.yolo import parse_yolo_arg, toggle_session_yolo
        from gateway.session_approval_mode import publish_session_yolo
        from gateway.slash_access import policy_for_runner_source
        try:
            choice = parse_yolo_arg(event.get_command_args())
        except ValueError as usage:
            return EphemeralReply(str(usage))
        session_key = self._session_key_for_source(event.source)
        persisted, persist = False, None
        if (store := self.session_store) is not None:
            # A first-message /yolo has no routing entry yet; materialize it so the flag has a home.
            persisted = (await self.async_session_store.get_or_create_session(event.source)).yolo is True
            persist = lambda on: store.set_session_yolo(session_key, on)
        # The direction is decided once and handed to the toggle, so the checks always guard the
        # state actually written: a toggle re-reading the flag after a concurrent turn-off would turn
        # it on unchecked. Only switching ON is gated: OFF is the safe direction, and refusing it
        # would strand a bypass already on in a now-refused chat.
        enable = not (persisted or is_session_yolo_enabled(session_key)) if choice is None else choice
        if enable:
            # Under approval delegation the requester must not enable the bypass for
            # their own session: that would skip the admin-routed approval path.
            from gateway.approval_delegation import delegation_bypass_refusal
            if (refusal := delegation_bypass_refusal(event.source)) is not None:
                return EphemeralReply(refusal)
            # The central slash gate can expose /yolo to non-admins via user_allowed_commands, so
            # enforce admin again at this side-effect boundary, as /approvals does.
            if not policy_for_runner_source(self, event.source).is_admin(event.source.user_id):
                return EphemeralReply(t("gateway.yolo.admin_only"))
            # The bypass is keyed by session, not sender: in a chat several people share, every
            # member would inherit it.
            if not is_single_principal_session(
                    event.source, group_sessions_per_user=getattr(self.config, "group_sessions_per_user", True),
                    thread_sessions_per_user=getattr(self.config, "thread_sessions_per_user", False)):
                return EphemeralReply(t("gateway.yolo.shared_refused"))
        # Off the loop: the persist is a routing-store write (thread-safe, like AsyncSessionStore's calls).
        await asyncio.to_thread(toggle_session_yolo, session_key, enabled=enable, persist=persist)
        await asyncio.to_thread(publish_session_yolo, self, session_key)
        return EphemeralReply(t("gateway.yolo.enabled" if enable else "gateway.yolo.disabled"))

    async def _handle_verbose_command(self, event: MessageEvent) -> str:
        """Handle /verbose — cycle tool progress display mode (off → new → all → verbose → log) per
        *current platform*, saved to ``display.platforms.<platform>.tool_progress``. Gated by
        ``display.tool_progress_command`` (default off)."""
        from gateway.run import _load_gateway_config
        from gateway.session_setting_commands import local_live
        config_path, platform_key = self._display_config_target(event)
        live = local_live(self, event.source)
        try:
            user_config = _load_gateway_config()
            gate_enabled = is_truthy_value(cfg_get(user_config, "display", "tool_progress_command"),
                                           default=False)
        except Exception:
            user_config, gate_enabled = {}, False
        # The opt-in gate is for messaging chats; a local session always owned /verbose.
        if not gate_enabled and live is None:
            return t("gateway.verbose.not_enabled")
        # Cycle mode (per-platform), reading the current effective mode via the resolver. ``log``
        # (tool calls to a log file instead of the chat) is a messaging mode: a local client renders
        # every tool event itself.
        from gateway.display_config import resolve_display_setting
        cycle = ["off", "new", "all", "verbose"] + ([] if live is not None else ["log"])
        current = (getattr(live, "tool_progress_mode", None) if live is not None else None) or \
            resolve_display_setting(user_config, platform_key, "tool_progress", "all")
        requested = event.get_command_args().strip().lower()
        if requested and requested not in cycle:
            return t("gateway.verbose.usage", modes="|".join(cycle))
        new_mode = requested or cycle[(cycle.index(current if current in cycle else "all") + 1) % len(cycle)]
        if live is not None:
            live.tool_progress_mode = new_mode  # what ``config.get verbose`` and the next tool event read
        description = t(f"gateway.verbose.mode_{new_mode}")
        try:
            _write_raw_config_leaf(config_path, ("display", "platforms", platform_key, "tool_progress"), new_mode)
            return f"{description}\n" + t("gateway.verbose.saved_suffix", platform=platform_key)
        except Exception as e:
            logger.warning("Failed to save tool_progress mode: %s", e)
            return f"{description}\n" + t("gateway.verbose.save_failed", error=e)

    async def _handle_busy_command(self, event: MessageEvent) -> str | EphemeralReply:
        """Handle /busy — control what happens when messaging while Hermes is working."""
        from gateway.session_setting_commands import local_live, session_busy_mode
        arg = event.get_command_args().strip().lower()
        live = local_live(self, event.source)
        if not arg or arg == "status":
            mode = session_busy_mode(self, live) if live is not None else self._effective_busy_input_mode(event.source)
            behavior = t(_BUSY_MODE_BEHAVIOR.get(mode, _BUSY_MODE_BEHAVIOR["interrupt"])[0])
            return EphemeralReply(t("gateway.busy.status", mode=mode, behavior=behavior))
        if arg not in _BUSY_MODE_BEHAVIOR:
            return EphemeralReply(t("gateway.busy.unknown_mode", arg=arg))

        # Persist before mutate
        from cli import save_config_value
        if not save_config_value("display.busy_input_mode", arg):
            return EphemeralReply(t("gateway.busy.save_failed"))
        if live is not None:
            live.busy_input_mode = arg  # the frozen session does not re-read config.yaml
        profile_name = self._busy_profile_name_for_source(event.source)
        if profile_name:
            from gateway.run import _load_gateway_config
            self._snapshot_profile_busy_modes(profile_name, _load_gateway_config())
        else:
            self._busy_input_mode = arg
            # busy_input_mode is also the source of truth for the text mode — re-derive it so the
            # adapter refresh below doesn't keep a stale value and keep interrupting.
            self._busy_text_mode = self._load_busy_text_mode()

        adapter = self._delivery_adapter_for(event.source)
        if adapter is not None:
            adapter._busy_text_mode = self._effective_busy_text_mode(event.source)
        return EphemeralReply(t("gateway.busy.set", mode=arg, behavior=t(_BUSY_MODE_BEHAVIOR[arg][1])))

    async def _handle_footer_command(self, event: MessageEvent) -> str:
        """Handle /footer command — toggle the runtime-metadata footer."""
        from gateway.run import _load_gateway_config, _resolve_gateway_model
        from gateway.runtime_footer import format_runtime_footer, resolve_footer_config
        config_path, platform_key = self._display_config_target(event)
        arg = event.get_command_args().strip().lower()
        try:
            user_config: dict = _load_gateway_config()
        except Exception as e:
            return t("gateway.config_read_failed", error=e)
        effective = resolve_footer_config(user_config, platform_key)

        def _state(enabled: bool) -> str:
            return t("gateway.footer.state_on") if enabled else t("gateway.footer.state_off")
        if arg in {"status", "?"}:
            return t("gateway.footer.status", state=_state(effective["enabled"]),
                     fields=", ".join(effective.get("fields") or []), platform=platform_key)
        if arg and arg not in _FOOTER_STATE_BY_ARG:
            return t("gateway.footer.usage")
        new_state = _FOOTER_STATE_BY_ARG[arg] if arg else not effective["enabled"]
        try:
            # A local session writes the ``cli`` key, as /reasoning show|hide saves: every local
            # surface reads it (gateway.display_config.local_display_config), so the setting holds
            # wherever it was set (T7). A chat's /footer keeps the global key it always wrote.
            leaf = (("display", "platforms", platform_key) if event.source.platform == Platform.LOCAL
                    else ("display",)) + ("runtime_footer", "enabled")
            _write_raw_config_leaf(config_path, leaf, new_state)
        except Exception as e:
            logger.warning("Failed to save runtime_footer.enabled: %s", e)
            return t("gateway.config_save_failed", error=e)
        example = ""
        if new_state:
            # Preview the model the next turn runs: the turn's own resolver (session /model >
            # channel_overrides > config.yaml); an unresolvable route still previews the config model.
            try:
                preview_model, _ = self._resolve_session_agent_runtime(source=event.source, user_config=user_config)
            except Exception:  # health: allow BLE001 -- a broken route must not break /footer on
                logger.debug("Footer preview: session runtime unresolvable", exc_info=True)
                preview_model = _resolve_gateway_model(user_config)
            preview = format_runtime_footer(
                model=preview_model or None, context_tokens=0, context_length=None,
                fields=effective.get("fields") or ["model", "context_pct", "cwd"])
            if preview:
                example = t("gateway.footer.example_line", preview=preview)
        return t("gateway.footer.saved", state=_state(new_state), example=example)

    async def _handle_reload_command(self, event: MessageEvent) -> Optional[str]:
        """``/reload mcp|skills``: run that reload; bare or unknown lists the subcommands (the ``.env``
        reload of a bare ``/reload`` is the terminal's: the gateway reads its own environment)."""
        sub = (event.get_command_args().split() or [""])[0].lower()
        handler = {"mcp": self._handle_reload_mcp_command, "skills": self._handle_reload_skills_command}.get(sub)
        return await handler(event) if handler else t("commands.reload_usage")

    async def _handle_reload_mcp_command(self, event: MessageEvent) -> Optional[str]:
        """Handle /reload mcp — reconnect MCP servers and rebuild the cached agent. Reloading
        invalidates the provider prompt cache (tool schemas live in the system prompt), so it routes
        through slash-confirm; "Always Approve" persists ``approvals.mcp_reload_confirm: false``. A word typed
        after it (``/reload mcp now|always|cancel``) is that answer, as on the RPC transports."""
        from approval.slash_confirm import (MCP_RELOAD_GATE, clear, gate_on, get_pending, mcp_reload_choice,
                                            mcp_reload_opt_out)
        session_key = self._session_key_for_source(event.source)

        async def _on_confirm(choice: str) -> Optional[str]:
            if choice == "cancel":
                return t("gateway.reload_mcp.cancelled")
            # once / always → run the reload; ``always`` then saves the opt-out, as on the RPC transports.
            result = await self._execute_mcp_reload(event)
            saved, line = mcp_reload_opt_out(choice)
            if saved:
                logger.info("User opted out of /reload mcp confirmation (session=%s)", session_key)
            return f"{result}\n\n{line}" if line else result

        typed = (event.get_command_args().split(maxsplit=1) + [""])[1]
        if (choice := mcp_reload_choice({"answer": typed})) is not None:
            # A typed answer settles an earlier /reload mcp prompt too: left live, its button or a bare
            # "yes" would reload a second time.
            if (pending := get_pending(session_key)) and pending.get("command") == "reload mcp":
                clear(session_key, confirm_id=pending["confirm_id"])
            return await _on_confirm(choice)
        # Read the gate fresh from disk so a prior "always" click takes effect on the next
        # invocation without restarting the gateway.
        if not gate_on(self._read_user_config(), MCP_RELOAD_GATE):
            return await self._execute_mcp_reload(event)
        # Route through slash-confirm. The primitive sends the prompt and stores the resume handler;
        # the button/text response triggers ``_resolve_slash_confirm`` which invokes the handler
        # with the chosen outcome.
        return await self._request_slash_confirm(
            event=event, command="reload mcp", title="/reload mcp",
            message=t("gateway.reload_mcp.confirm_prompt"), handler=_on_confirm)

    async def _handle_reload_skills_command(self, event: MessageEvent) -> str:
        """Handle /reload skills — rescan skills dir, queue a note for next turn. Skills are invoked at
        runtime, not baked into the system prompt, so this does NOT clear the prompt cache. The diff
        goes into ``_pending_skills_reload_notes[session_key]``, prepended to the NEXT user message —
        nothing out-of-band, so alternation is preserved."""
        try:
            from agent.skill_commands import reload_skills

            # _run_in_executor_with_context, not a bare hop: the rescan walks
            # get_hermes_home()/skills, a contextvar override under multiplex.
            result = await self._run_in_executor_with_context(reload_skills)
            added, removed = result.get("added", []), result.get("removed", [])  # [{"name", "description"}]
            total = result.get("total", 0)
            # Let adapters refresh platform-side state that cached the skill list at startup (today:
            # Discord /skill autocomplete — otherwise new skills stay invisible and deleted ones
            # error). Adapters without refresh_skill_group are skipped; the in-process reload suffices.
            for adapter in list(self.adapters.values()):
                refresh = getattr(adapter, "refresh_skill_group", None)
                try:
                    maybe = refresh() if callable(refresh) else None
                    if inspect.isawaitable(maybe):
                        await maybe
                except Exception as exc:
                    logger.warning("Adapter %s refresh_skill_group raised: %s",
                                   getattr(adapter, "name", adapter), exc)

            lines = [t("gateway.reload_skills.header")]
            if not added and not removed:
                lines += [t("gateway.reload_skills.no_new"), t("gateway.reload_skills.total", count=total)]
                return "\n".join(lines)

            def _fmt_line(item: dict) -> str:
                nm, desc = item.get("name", ""), item.get("description", "")
                return (t("gateway.reload_skills.item_with_desc", name=nm, desc=desc) if desc
                        else t("gateway.reload_skills.item_no_desc", name=nm))

            # Queue a one-shot note for the next user turn in this session too. Format matches how
            # the system prompt renders pre-existing skills (``    - name: description``) so the
            # model reads the diff in the same shape as its original skill catalog.
            sections = ["[USER INITIATED SKILLS RELOAD:"]
            for i18n_key, note_header, items in (
                ("gateway.reload_skills.added_header", "Added Skills:", added),
                ("gateway.reload_skills.removed_header", "Removed Skills:", removed)):
                if items:
                    formatted = [_fmt_line(item) for item in items]
                    lines += [t(i18n_key)] + formatted
                    sections += ["", note_header] + formatted
            lines.append(t("gateway.reload_skills.total", count=total))
            sections += ["", "Use skills_list to see the updated catalog.]"]
            session_key = self._session_key_for_source(event.source)
            if not hasattr(self, "_pending_skills_reload_notes"):
                self._pending_skills_reload_notes = {}
            if session_key:
                self._pending_skills_reload_notes[session_key] = "\n".join(sections)
            return TextReply("\n".join(lines))
        except Exception as e:
            logger.warning("Skills reload failed: %s", e)
            return t("gateway.reload_skills.failed", error=e)

    async def _handle_bundles_command(self, event: MessageEvent) -> str:
        """Handle /bundles — list installed skill bundles (mirrors the CLI handler). Bundles are
        loaded by invoking their own ``/<slug>`` command, not by this one."""
        reply = _execute("bundles")
        if "error" in reply.data:
            logger.warning("Bundles command unavailable: %s", reply.data["error"])
            return reply.text
        bundles = reply.data["bundles"]
        if not bundles:
            return t("gateway.bundles.none", dir=reply.data["dir"])
        lines = [t("gateway.bundles.header", count=len(bundles)), ""]
        for info in bundles:
            skills = info.get("skills", [])
            desc = info.get("description") or t("gateway.bundles.default_desc", count=len(skills))
            lines += [t("gateway.bundles.item", slug=info["slug"], desc=desc, count=len(skills))] + [f"    · {s}" for s in skills]
        return TextReply("\n".join(lines + ["", t("gateway.bundles.invoke_hint")]))

    def _blocking_approval_or_stale(self, event: MessageEvent, stale_key: str, none_key: str,
                                    resolve_all: bool = False, choice: str = "once", target: str | None = None,
                                    numbers: Optional[list[int]] = None):
        """``(session_key, None, request_ids)`` when an agent thread is blocked on approval and the
        sender may answer the approvals this command selects (*choice* names its ``/approve`` or
        ``/deny`` for the chat's slash policy: the bare-word "always" lands here without dispatch's
        gate), else ``(session_key, reply, [])``. Which ones: ``approval.schedule_card.typed_answer_targets``
        (*target* ``jobs`` / ``command``, *numbers* from the list below); an approve naming no card while a
        command and a job suggestion both wait, or naming no number while several commands wait, answers
        nothing and asks which one.
        A pending-approvals entry with no blocked thread is a stale prompt: drop it and say so."""
        from approval.gate import has_blocking_approval
        from approval.schedule_card import has_required_approval, typed_answer_targets
        session_key = self._session_key_for_source(event.source)
        if has_blocking_approval(session_key):
            from gateway.relay.admitted_authors import answer_admitted
            from gateway.approval_actor import answerable_request_ids, refusal_text
            from gateway.slash_access import policy_for_runner_source
            targets = typed_answer_targets(session_key, target=target, resolve_all=resolve_all, approve=choice != "deny",
                                           numbers=numbers)
            may_answer = partial(answerable_request_ids, session_key, event.sender_id(), choice=choice,
                                 admin_ids=policy_for_runner_source(self, event.source), admitted=answer_admitted(event))
            if targets is None:
                if not has_required_approval(session_key):
                    return session_key, t("gateway.approve.suggestion_waiting"), []
                waiting = typed_answer_targets(session_key, target="command", resolve_all=True) or []
                if target is None and len(waiting) == 1:
                    return session_key, t("gateway.approve.choose_card"), []
                refused_by = [name for rid in waiting if (name := may_answer(request_id=rid)[1])]
                if refused_by and len(refused_by) == len(waiting):  # nothing here for this sender to choose from
                    return session_key, refusal_text(refused_by[0]), []
                return session_key, _choose_command_text(session_key, self._typed_command_prefix_for(event.source.platform)), []
            ids = []
            for request_id in targets:
                picked, requester = may_answer(request_id=request_id)
                if requester:
                    return session_key, refusal_text(requester), []
                ids += picked
            return (session_key, None, ids) if ids else (session_key, t(none_key), [])
        _approval_state = self._peek_session_state(session_key)
        if _approval_state is not None and _approval_state.persistent.approvals is not None:
            _approval_state.persistent.approvals = None
            return session_key, t(stale_key), []
        return session_key, t(none_key), []

    async def _try_handle_delegated_approval(
        self, event: MessageEvent, choice: str
    ) -> Optional[str]:
        """Check if this is a delegated approval and handle it.

        Returns a response string if delegation was handled, or None if
        this is not a delegated approval (caller should proceed with
        normal approval logic).

        Shared by /approve and /deny handlers.
        """
        from gateway.approval_delegation import (
            is_admin_user, pending_delegations_for_admin,
            release_delegation_request, resolve_delegation,
            delivery_adapter_for_platform, source_profile,
        )
        source = event.source
        _src_plat = source.platform.value if hasattr(source.platform, "value") else str(source.platform)
        _src_chat_id = str(source.chat_id or "")
        _src_uid = str(source.user_id or "")
        _deleg_profile = source_profile(source)

        if resolve_delegation(_src_plat, _src_chat_id, _deleg_profile) is None:
            return None  # Not a delegated admin chat

        # Verify the user is a configured admin — typed /approve or /deny must
        # come from the actual admin, not just any member of the admin's chat.
        if not is_admin_user(_src_plat, _src_uid):
            logger.warning(
                "[approval-delegation] Unauthorized user %s (%s) "
                "attempted to resolve delegated approval",
                _src_uid, _src_plat,
            )
            return None  # Silently ignore — attacker shouldn't know delegation exists

        def _reply(key: str, fallback: str) -> str:
            try:
                from agent.i18n import t as _t
                v = _t(key)
                return fallback if (not v or v.startswith("gateway.")) else v
            except Exception:
                return fallback

        # Only requests the delegation entry actually BINDS are resolvable here —
        # never another pending approval in the user's session (e.g. one whose
        # redirect fell back to the user's own chat, or an older entry).
        candidates = pending_delegations_for_admin(_src_plat, _src_chat_id, _deleg_profile)
        if not candidates:
            return None  # Nothing delegated is pending — normal handler answers

        raw_args = ""
        try:
            raw_args = str(event.get_command_args() or "").strip()
        except Exception:
            raw_args = ""
        tokens = raw_args.split()
        lowered = [tok.lower() for tok in tokens]
        resolve_all = "all" in lowered
        extra: list[str] = []
        if choice != "deny":
            for tok, low in zip(tokens, lowered):
                if low == "all" or low in _APPROVE_CHOICE_BY_ARG:
                    continue
                extra.append(tok)
            if any(low in ("always", "permanent", "permanently") for low in lowered):
                choice = "always"
            elif any(low in ("session", "ses") for low in lowered):
                choice = "session"
            else:
                choice = "once"
        else:
            for tok, low in zip(tokens, lowered):
                if low == "all":
                    continue
                extra.append(tok)

        # A selector prefix picks one delegated session/request when several are
        # pending; ambiguity without one is refused (never guess which user).
        selector = extra[0] if extra else ""
        selected = None
        selector_matched = False
        selected_ids: Optional[list[str]] = None
        if selector:
            # A request-id prefix is more specific than a session prefix: keep the
            # matched request, not just its session — resolving pending_ids[:1]
            # would settle the OLDEST request instead of the one the admin named.
            rid_hits = [(c, rid) for c in candidates for rid in c[2] if rid.startswith(selector)]
            session_hits = [c for c in candidates if c[0].startswith(selector)]
            if len(rid_hits) == 1:
                selected, selector_matched = rid_hits[0][0], True
                selected_ids = [rid_hits[0][1]]
            elif len(rid_hits) > 1:
                return _reply("gateway.approval_delegation.ambiguous",
                              "Multiple delegated approvals are pending — tap a button card, or add an id prefix.")
            elif len(session_hits) == 1:
                selected, selector_matched = session_hits[0], True
            elif len(session_hits) > 1:
                return _reply("gateway.approval_delegation.ambiguous",
                              "Multiple delegated approvals are pending — tap a button card, or add an id prefix.")
        if selected is None:
            if len(candidates) == 1:
                if selector and choice != "deny":
                    return _reply("gateway.approval_delegation.expired",
                                  "This approval request has expired.")
                selected = candidates[0]
            else:
                return _reply("gateway.approval_delegation.ambiguous",
                              "Multiple delegated approvals are pending — tap a button card, or add an id prefix.")

        target_sk, _entry, pending_ids = selected
        reason = ""
        if choice == "deny":
            reason = (" ".join(extra[1:] if selector_matched else extra))[:280].strip()

        from approval.gate import approve_gateway_text_requests, resolve_gateway_approval

        # Resolve ONLY the selected bound ids — an id prefix settles that request;
        # without one, oldest first like the in-session handler, never FIFO over
        # the whole session queue.
        if selected_ids is not None:
            target_ids = selected_ids
        else:
            target_ids = pending_ids if resolve_all else pending_ids[:1]
        if choice == "deny":
            # Denial is always allowed (there is no Deny-only contract for denials).
            count = sum(
                resolve_gateway_approval(target_sk, choice, reason=reason or None, request_id=rid)
                for rid in target_ids
            )
        else:
            # Same shared contract as the in-session /approve: refuse the whole
            # selection if a Deny-only text prompt is included, and use the tier
            # each request was actually granted (a request that offered less than
            # asked settles at its own widest tier — never report a wider grant).
            settled = approve_gateway_text_requests(target_sk, choice, target_ids)
            if settled is None:
                notice = _reply("gateway.exec_approval.text_prompt_deny_only",
                                "The full approval prompt is too long for this platform, so only Deny is offered. Review it in the CLI or Desktop app.")
                return f"⛔ (0/{len(target_ids)}) — {notice}" if len(target_ids) > 1 else notice
            count = len(settled)
            if count:
                choice = next((c for c in ("always", "session", "once") if c in settled), choice)
        for rid in target_ids:
            release_delegation_request(_src_plat, _src_chat_id, target_sk, rid,
                                       profile=_deleg_profile)

        if not count:
            return _reply("gateway.approval_delegation.expired",
                          "This approval request has expired.")

        # Notify original user (cross-platform)
        user_platform = _entry.get("user_platform", "")
        user_chat_id = _entry.get("user_chat_id", "")
        user_chat_meta = _entry.get("user_chat_meta")

        if user_chat_id and user_platform:
            from gateway.config import Platform as _Plat
            _user_plat_enum = None
            try:
                _user_plat_enum = _Plat(user_platform)
            except (ValueError, KeyError):
                pass
            _user_thread = (user_chat_meta.get("thread_id") if isinstance(user_chat_meta, dict) else None)
            _user_adapter = (
                delivery_adapter_for_platform(self, _user_plat_enum, _deleg_profile,
                                              chat_id=user_chat_id, thread_id=_user_thread)
                if _user_plat_enum else None)
            if _user_adapter:
                try:
                    from agent.async_utils import safe_schedule_threadsafe
                    try:
                        from agent.i18n import t as _t
                        _notify_key = "admin_approved" if choice != "deny" else "admin_denied"
                        _notify_msg = _t(f"gateway.approval_delegation.{_notify_key}")
                    except Exception:
                        _notify_msg = "✅ Admin approved. Executing..." if choice != "deny" else "❌ Admin denied the operation."
                    _notify_fut = safe_schedule_threadsafe(
                        _user_adapter.send(
                            user_chat_id,
                            _notify_msg,
                            metadata=user_chat_meta,
                        ),
                        asyncio.get_running_loop(),
                        logger=logger,
                        log_message="Delegation user notify error",
                    )
                    if _notify_fut is not None:
                        await asyncio.wrap_future(_notify_fut)
                except Exception:
                    pass

        logger.info(
            "Admin resolved delegated approval for session %s (%s)",
            target_sk[:16], choice,
        )
        try:
            from agent.i18n import t as _t
            _res_key = "resolved_approved" if choice != "deny" else "resolved_denied"
            return _t(f"gateway.approval_delegation.{_res_key}", choice=choice)
        except Exception:
            return f"{'Approved' if choice != 'deny' else 'Denied'} ({choice})."

    async def _handle_approve_command(self, event: MessageEvent) -> Optional[str]:
        """Handle /approve — unblock waiting agent thread(s). They block inside approval/gate.py;
        signalling the event resumes them so the command executes inline (same flow as the CLI)."""
        # Approval delegation: an admin may resolve approvals belonging to *other*
        # users' sessions, so this check must run BEFORE the local pending-approval
        # gate below (which would answer "nothing pending" in the admin's own chat).
        _delegated_result = await self._try_handle_delegated_approval(event, "approve")
        if _delegated_result is not None:
            return _delegated_result

        # Delegated-away session: the notification was redirected to an admin, but
        # the agent thread still blocks on the LOCAL queue entry — without this
        # gate the user could type /approve in their own chat and self-resolve
        # the approval that delegation deliberately routed away from them.
        # (/deny intentionally stays available: refusing is always safe; an admin
        # who IS a participant of this chat can still approve; and a session whose
        # redirect FAILED has no live entry, so the normal self-approve UX holds.)
        _deleg_gate_on = False
        try:
            from gateway.approval_delegation import (
                is_delegation_enabled, is_admin_user, is_session_delegated_away,
            )
            _deleg_gate_on = is_delegation_enabled()
            if _deleg_gate_on:
                _src = event.source
                _sk = self._session_key_for_source(_src)
                if (_sk and is_session_delegated_away(_sk)
                        and not is_admin_user(
                            _src.platform.value if hasattr(_src.platform, "value") else str(_src.platform),
                            str(_src.user_id or ""))):
                    logger.warning(
                        "[approval-delegation] Blocked non-admin self-approve for delegated session %s",
                        _sk[:16],
                    )
                    try:
                        from agent.i18n import t as _t
                        return _t("gateway.approval_delegation.admin_only")
                    except Exception:
                        return "⛔ This approval was delegated to an admin. Only the admin can approve it."
        except Exception as _deleg_gate_err:
            if _deleg_gate_on:
                # Delegation is enabled: a gate that cannot be evaluated must not fail
                # open — that would let the requester answer the routed-away approval.
                logger.warning(
                    "[approval-delegation] Self-approve gate check failed — failing closed: %s",
                    _deleg_gate_err)
                try:
                    from agent.i18n import t as _t
                    return _t("gateway.approval_delegation.admin_only")
                except Exception:
                    return "⛔ This approval was delegated to an admin. Only the admin can approve it."
            logger.debug("[approval-delegation] Self-approve gate check failed: %s", _deleg_gate_err)

        from approval.gate import approve_gateway_text_requests
        from approval.schedule_card import pending_gateway_approvals
        # Args: "all", "all session", "all always", "session", "always" ("always" beats "session").
        args = event.get_command_args().strip().lower().split()
        # ``/approve 1,3`` (or ``1 3``) keeps only those jobs of a batched schedule card; without numbers
        # the card keeps every job, and the reply names them (a Desktop viewer may have unticked some).
        # Job numbers or ``jobs`` answer the job suggestion; anything else a required approval first.
        session_key = self._session_key_for_source(event.source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        selection = _approve_selection(session_key, args)
        if selection.refusal:
            return t(selection.refusal)
        include = selection.jobs
        session_key, stale, request_ids = self._blocking_approval_or_stale(
            event, "gateway.approval_expired", "gateway.approve.no_pending", resolve_all="all" in args,
            target=selection.target, numbers=selection.commands)
        if stale:
            return stale
        choices = {_APPROVE_CHOICE_BY_ARG[a] for a in args if a in _APPROVE_CHOICE_BY_ARG}
        choice = "always" if "always" in choices else "session" if "session" in choices else "once"
        cards = pending_gateway_approvals(session_key, request_ids)
        if selection.unreadable or (include is not None and "all" in args):  # nothing is answered
            return t("gateway.approve.no_such_jobs", numbers=selection.unreadable or " ".join(args))
        if include is not None:
            job_cards = [card for card in cards if card.get("jobs")]  # one card: numbers never go with "all"
            total = len(job_cards[0]["jobs"]) if job_cards else 0
            missing = [i for i in include if not 1 <= i <= total]
            if missing or not total:
                return t("gateway.approve.no_such_jobs", numbers=", ".join(map(str, missing or include)))
        # Exactly the approvals the sender was checked against, never "the oldest" again. Each settles
        # at its own widest offered tier, so one request without Always never downgrades the batch.
        settled = approve_gateway_text_requests(session_key, choice, request_ids, include=include)
        if settled is None:
            notice = t("gateway.exec_approval.text_prompt_deny_only")
            return f"⛔ (0/{len(request_ids)}) — {notice}" if len(request_ids) > 1 else notice
        if not settled:
            return t("gateway.approve.no_pending")
        count = len(settled)
        choice = next(c for c in ("always", "session", "once") if c in settled)  # the widest grant made
        confirmation_text = _approved_text(choice, count, cards, include) + _suggestion_still_waiting(session_key)
        logger.info("User approved %d dangerous command(s) via /approve (%s)", count, choice)
        return await self._deliver_approval_confirmation(event, confirmation_text, "approve")

    async def _handle_deny_command(self, event: MessageEvent) -> str:
        """Handle /deny — reject pending dangerous command(s) with a definitive BLOCKED result, as in
        the CLI. ``/deny`` denies the oldest; ``/deny all`` denies everything.

        ``/deny <reason>`` (or ``/deny all <reason>``) attaches a one-line reason that is relayed back to
        the agent so it can adapt instead of only hearing "denied". Ported from qwibitai/nanoclaw#2832.
        """
        # Approval delegation: as in /approve, must run BEFORE the local
        # pending-approval gate (the admin resolves *other* sessions).
        _delegated_result = await self._try_handle_delegated_approval(event, "deny")
        if _delegated_result is not None:
            return _delegated_result

        from approval.gate import resolve_gateway_approval
        from approval.schedule_card import pending_gateway_approvals
        # A leading "all" denies every pending command; the rest (or the whole arg string without
        # "all") is the optional deny reason relayed to the agent, capped to a sane one-liner.
        raw_args = event.get_command_args().strip()
        tokens = raw_args.split()
        resolve_all = bool(tokens) and tokens[0].lower() == "all"
        # ``/deny jobs [reason]`` (or ``/deny all jobs``) answers the job suggestion; ``/deny command`` the command.
        lead = tokens[:2] if resolve_all else tokens[:1]
        target = lead[-1].lower() if lead and lead[-1].lower() in _ANSWER_TARGETS else None
        jobs = target is not None
        session_key, stale, request_ids = self._blocking_approval_or_stale(
            event, "gateway.deny.stale", "gateway.deny.no_pending", resolve_all=resolve_all, choice="deny",
            target=target)
        if stale:
            return stale
        for word in lead[:len(lead) if jobs else int(resolve_all)]:  # what selected the card is no reason
            raw_args = raw_args[raw_args.lower().index(word.lower()) + len(word):]
        reason = raw_args[:280].strip()
        jobs_only = _all_job_cards(pending_gateway_approvals(session_key, request_ids))
        count = sum(resolve_gateway_approval(session_key, "deny", reason=reason or None, request_id=rid)
                    for rid in request_ids)
        if not count:
            return t("gateway.deny.no_pending")
        logger.info("User denied %d dangerous command(s) via /deny%s", count,
                    " (with reason)" if reason else "")
        key = "gateway.deny.denied" + ("_reason" if reason else "") + ("_plural" if count > 1 else "_singular")
        if jobs_only:  # a job card ran no command: "nothing was saved" is what the user needs to hear
            key = "gateway.deny.job_declined" + ("_reason" if reason else "")
        confirmation_text = t(key, count=count, reason=reason) + _suggestion_still_waiting(session_key)
        return await self._deliver_approval_confirmation(event, confirmation_text, "deny")

    async def _handle_curator_command(self, event: MessageEvent) -> str:
        """Handle /curator — the ``hermes curator`` handler set (status by default), as main's CLI ran
        it in-process; its printed report is the reply. Runs in the executor with the session's
        context so the profile's skills tree and curator state are the ones read and written."""
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from hermes_cli.curator import cli_main
        tokens = shlex.split(event.get_command_args() or "") or ["status"]

        def _run() -> str:
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(out):
                try:
                    cli_main(tokens)
                except SystemExit:
                    pass  # argparse exits on --help/usage errors; its text is the reply
                except Exception as exc:  # health: allow BLE001 -- main's CLI handler: the failure line is the reply
                    print(t("cli.commands.curator.failed", error=exc))
            return out.getvalue().rstrip()

        return await self._run_in_executor_with_context(_run)

    async def _handle_debug_command(self, event: MessageEvent) -> str:
        """Handle /debug — bare: privacy notice only; ``upload``: upload ONLY the allowlisted public
        summary (no log or message text); full logs go to private storage via
        ``hermes debug share --nous`` from the CLI."""
        from hermes_cli.debug import (_GATEWAY_PRIVACY_NOTICE, _best_effort_sweep_expired_pastes,
                                      _is_dpaste_url, _schedule_auto_delete, upload_to_pastebin)
        from hermes_cli.debug_redaction import redact_debug_support_text
        from hermes_cli.debug_summary import collect_public_summary

        words = {w.lower() for w in (event.get_command_args() or "").split()}
        wants_local = "local" in words
        is_local_session = getattr(event.source, "platform", None) == Platform.LOCAL
        if not wants_local and ("upload" not in words or words - {"upload", "nous"}):
            # Notice first, upload only on the explicit `/debug upload` (#94876): a bare /debug is
            # not consent to publish this session's logs, nor is `/debug do not upload`.
            hint = t("gateway.debug.upload_hint_local" if is_local_session else "gateway.debug.upload_hint")
            return f"{_GATEWAY_PRIVACY_NOTICE}\n\n{hint}"
        if wants_local and not is_local_session:
            # From a chat the report can't stay on the machine; `/debug local` must never fall
            # through to the public paste. `/debug upload` is the upload form.
            return t("gateway.debug.local_refused")
        if wants_local:
            # A local session's `/debug local` (main's CLI form) asks for the report on this machine:
            # return the redacted report for the client to show, with no network call at all (not
            # even the expired-paste sweep). Uploading stays on the explicit `/debug upload` form (T7).
            from hermes_cli.debug import collect_share_bundle

            def _collect_local():
                return collect_share_bundle(log_lines=200)["report"]

            return await self._run_in_executor_with_context(_collect_local)
        if "nous" in words:
            # `/debug nous upload` consents to private Nous storage; the gateway only has the public
            # paste, so refuse rather than publish under a consent that named another destination.
            return t("gateway.debug.nous_refused")

        def _collect_and_upload():  # blocking I/O (dump capture, log reads, uploads) -> thread
            _best_effort_sweep_expired_pastes()
            report = collect_public_summary(log_lines=200)
            try:
                urls = {t("gateway.debug.report_label"): upload_to_pastebin(report)}
            except Exception as exc:
                return t("gateway.debug.upload_failed", error=redact_debug_support_text(exc))
            _schedule_auto_delete(list(urls.values()))  # paste.rs only; dpaste.com has no delete
            label_width = max(len(k) for k in urls)
            # The 6-hour line is only true for paste.rs; the privacy notice above already states
            # the dpaste.com fallback retention, so drop the line rather than contradict it.
            auto_delete = [] if any(map(_is_dpaste_url, urls.values())) else [
                t("gateway.debug.auto_delete")]
            return "\n".join([_GATEWAY_PRIVACY_NOTICE, "", t("gateway.debug.header"), "",
                              *(f"`{label:<{label_width}}`  {url}" for label, url in urls.items()),
                              "", *auto_delete, t("gateway.debug.full_logs_hint"),
                              t("gateway.debug.share_hint")])

        # _run_in_executor_with_context, not a bare hop: this collects the profile's logs/config off
        # ``get_hermes_home()`` and uploads them to a public paste. Losing the contextvar override
        # would publish the DEFAULT profile's diagnostics from another profile's chat.
        return await self._run_in_executor_with_context(_collect_and_upload)

    async def _handle_update_command(self, event: MessageEvent) -> str:
        """Handle /update — spawn ``hermes update`` detached (``setsid``) so it survives the gateway
        restart it may trigger; marker files let this or the next gateway process notify the user."""
        import json
        from gateway.approval_actor import opener_authority
        from gateway.run import _hermes_home, _resolve_hermes_bin
        from hermes_cli.config import is_managed, format_managed_message
        # Block non-messaging platforms (API server, webhooks, ACP); plugin platforms with
        # allow_update_command=True are also allowed.
        src = event.source
        if src.platform not in self._UPDATE_ALLOWED_PLATFORMS:
            try:
                from gateway.platform_registry import platform_registry
                # The answering bot's registration: a routed chat's profile may not load that plugin.
                entry = await self._authorize_source_prepared(src, lambda: self._under_authorization_profile(  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                    src, lambda: platform_registry.get(src.platform.value)))
                if not entry or not entry.allow_update_command:
                    return t("gateway.update.platform_not_messaging")
            except Exception:
                return t("gateway.update.platform_not_messaging")
        if is_managed():
            return f"✗ {format_managed_message(t('gateway.update.managed_action'))}"

        project_root = Path(project_root_str())

        # Not a git-managed install (docker/nix/desktop-app/source): refuse
        # with the steward's own update mechanism instead of git-pulling a
        # tree `hermes update` does not own.
        try:
            from hermes_cli.config import (
                detect_install_method,
                recommended_update_command_for_method,
            )

            method = detect_install_method(project_root)
            if method not in {"git", "unknown"}:
                return t("gateway.update.not_applicable", method=method,
                         command=recommended_update_command_for_method(method))
        except Exception:
            pass  # config unreadable — fall through to the .git check below

        git_dir = project_root / '.git'

        if not git_dir.exists():
            return t("gateway.update.not_git_repo")
        hermes_cmd = _resolve_hermes_bin()
        if not hermes_cmd:
            return t("gateway.update.hermes_cmd_not_found")
        if self._update_in_flight():  # before any write: the marker names who answers its prompts
            return t("gateway.update.already_running")
        pending_path = _hermes_home / ".update_pending.json"
        output_path = _hermes_home / ".update_output.txt"
        exit_code_path = _hermes_home / ".update_exit_code"
        pending = {
            "platform": src.platform.value, "chat_id": src.chat_id, "chat_type": src.chat_type,
            "user_id": src.user_id, "session_key": self._session_key_for_source(src),
            "timestamp": datetime.now().isoformat(), "authority": opener_authority(event)}  # who answers its prompts
        # ``profile``: the update watcher (possibly the NEXT gateway process) must answer through the
        # requester's own profile bot, not the default profile's adapter for the same platform;
        # ``transport_profile`` names the bot that received /update when a route re-homed the chat.
        from gateway.session_identity import transport_profile_of
        pending.update({k: v for k, v in (("thread_id", src.thread_id), ("message_id", event.message_id),
                                          ("profile", getattr(src, "profile", None)),
                                          ("transport_profile", transport_profile_of(src))) if v})
        _tmp_pending = pending_path.with_suffix(".tmp")
        _tmp_pending.write_text(json.dumps(pending), encoding="utf-8")
        _tmp_pending.replace(pending_path)
        exit_code_path.unlink(missing_ok=True)
        try:
            _spawn_detached_update(hermes_cmd, output_path, exit_code_path)
        except Exception as e:
            pending_path.unlink(missing_ok=True)
            exit_code_path.unlink(missing_ok=True)
            return t("gateway.update.start_failed", error=e)
        self._schedule_update_notification_watch()
        return t("gateway.update.starting")
