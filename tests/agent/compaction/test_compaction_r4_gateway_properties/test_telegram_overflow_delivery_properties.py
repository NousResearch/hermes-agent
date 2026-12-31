"""Zero-mock properties for Telegram overflow delivery: the tool-progress bubble and the final reply.

Every decision runs in the real objects: the real ``TelegramAdapter`` (``send``/``edit_message``/
``_edit_overflow_split``/``_send_overflow_continuation``, its error classifier and flood cooldown),
the real ``GatewayTurnProgressMixin`` on a real ``TurnContext`` (held bubble, content resets, owed
bubbles, overflow roll, idle-tick redelivery) and the real ``GatewayStreamConsumer`` final edit and
fallback send. Outcomes are scripted per Bot API send attempt from the alphabet ``ok``, ``flood``
(``RetryAfter``), ``parse`` / ``anchor`` (``BadRequest``), ``lost`` (``TimedOut`` after the message
landed), ``reset`` (``ConnectionError`` before it landed) and ``error`` (any other exception).

Properties
* P1 progress (#151789): N progress lines held over the cap behind a flood window, R content resets
  inside it, then the window closes and the idle tick runs. The closed bubble gets exactly one edit;
  a row shows twice only when a send of it timed out after landing (the carried lines are retried on
  any non-flood failure, bounded); without a flood refusal every row shows; a flood refusal arms
  ``flood_until >= now + penalty`` and nothing is sent after it (no loop, no plain-text retry).
* P2 ``_edit_overflow_split``: the result matches a reference walk of the continuation ladder over
  the script (markdown then plain when finalizing, anchor drop, flood/lost stop rules):
  ``continuation_message_ids`` are exactly the receipts in order, ``delivered_chunks`` /
  ``last_message_id`` / ``message_id`` / ``total_chunks`` / ``undelivered_chunks`` agree with the
  script prefix, ``delivery_uncertain`` iff some send may have landed without a receipt, and no row is
  ever posted twice.
* P3 stream final (#160041): a continuation accepted before its receipt timed out is never resent
  (also after a plain or no-reply retry), every row shows once, the turn is ``delivery_uncertain``
  and ``final_content_delivered``; a continuation lost before landing is not resent either.
* P4 (strict xfail, production bug): a definitive continuation failure after an earlier
  continuation landed makes the fallback delete only the newest continuation and resend the whole
  answer, so the first chunk shows twice.

Stand-ins (network/SDK boundary only)
* ``ScriptedBot``: hand-written PTB ``Bot`` with ``send_message``/``edit_message_text``/
  ``delete_message`` recording a chat ``screen``; outcomes come from the per-example script.
* ``_install_ptb_standin``: when python-telegram-bot is not installed (the ordinary test env), a
  plain-module copy of its import surface (``telegram.error`` hierarchy with PTB's wording,
  ``ParseMode``/``ChatType``, opaque handler classes) so the adapter imports; the real package wins
  when present.
* ``adapter._telegram_chat_outbound_slot_secs = 0``: the per-instance pacing knob of the shared
  send+edit slot (1 s real sleep per call otherwise); it sizes a wait, it decides nothing here.
Each example gets a fresh ``HERMES_HOME`` (the sent-text index writes there).
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import importlib.util
import itertools
import queue
import re
import sys
import tempfile
import time
import types
from collections import Counter
from collections.abc import Collection

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st


def _install_ptb_standin() -> None:
    if "telegram" in sys.modules or importlib.util.find_spec("telegram") is not None:
        return

    class TelegramError(Exception):
        def __init__(self, message: str) -> None:
            super().__init__(message)
            self.message = message

    class NetworkError(TelegramError):
        pass

    class BadRequest(NetworkError):
        pass

    class TimedOut(NetworkError):
        def __init__(self, message: str = "Timed out") -> None:
            super().__init__(message)

    class RetryAfter(TelegramError):
        def __init__(self, retry_after: int) -> None:
            super().__init__(f"Flood control exceeded. Retry in {retry_after} seconds")
            self.retry_after = retry_after

    def module(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod
        return mod

    def opaque(name: str) -> type:
        return type(name, (), {"__init__": lambda self, *a, **k: None, "ALL_TYPES": []})

    errors = {cls.__name__: cls for cls in (TelegramError, NetworkError, BadRequest, TimedOut, RetryAfter)}
    for name in ("Forbidden", "InvalidToken", "Conflict"):
        errors[name] = type(name, (TelegramError,), {})
    submodules = {
        "error": module("telegram.error", **errors),
        "constants": module(
            "telegram.constants",
            ParseMode=enum.StrEnum("ParseMode", {"MARKDOWN": "Markdown", "MARKDOWN_V2": "MarkdownV2", "HTML": "HTML"}),
            ChatType=enum.StrEnum("ChatType", {"PRIVATE": "private", "GROUP": "group", "SUPERGROUP": "supergroup",
                                               "CHANNEL": "channel", "SENDER": "sender"})),
        "ext": module(
            "telegram.ext", **{n: opaque(n) for n in (
                "Application", "CommandHandler", "CallbackQueryHandler", "InlineQueryHandler", "MessageHandler",
                "TypeHandler", "ConversationHandler", "SimpleUpdateProcessor")},
            ApplicationHandlerStop=type("ApplicationHandlerStop", (Exception,), {}),
            ContextTypes=type("ContextTypes", (), {"DEFAULT_TYPE": object}), filters=types.SimpleNamespace()),
        "request": module("telegram.request", HTTPXRequest=opaque("HTTPXRequest"), BaseRequest=opaque("BaseRequest")),
    }
    module("telegram", **submodules, **{n: opaque(n) for n in (
        "Update", "Bot", "Message", "InlineKeyboardButton", "InlineKeyboardMarkup")})


_install_ptb_standin()

import telegram.error as tg_error

from gateway.config import Platform, PlatformConfig
from gateway.run_turn_progress import GatewayTurnProgressMixin
from gateway.session import SessionSource
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from gateway.turn_context import TurnContext
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from plugins.platforms.telegram.adapter import TelegramAdapter

PENALTY = 20  # seconds in the scripted RetryAfter: past the adapter's inline-wait cap, so it fails closed
CHAT = "12345"
OUTCOMES = ("ok", "flood", "parse", "anchor", "lost", "reset", "error")
FAILURES = frozenset({"parse", "anchor", "lost", "reset", "error"})


class _Sent:
    def __init__(self, message_id: int) -> None:
        self.message_id = message_id


class ScriptedBot:
    """PTB ``Bot`` at the network boundary: ``screen`` maps message id -> visible text."""

    def __init__(self, script=(), screen=None) -> None:
        self.script = list(script)
        self.screen: dict[str, str] = dict(screen or {})
        self.attempts: list[tuple[str, str, float]] = []  # (outcome, text, monotonic time)
        self.edits: list[str] = []
        self.receipts: list[str] = []  # ids of sends that landed AND answered, in order
        self._ids = itertools.count(201)

    async def send_message(self, *, chat_id, text, **_kw):
        outcome = self.script.pop(0) if self.script else "ok"
        self.attempts.append((outcome, text, time.monotonic()))
        if outcome == "flood":
            raise tg_error.RetryAfter(PENALTY)
        if outcome == "parse":
            raise tg_error.BadRequest("Can't parse entities: can't find end of the entity")
        if outcome == "anchor":
            raise tg_error.BadRequest("Message to be replied not found")
        if outcome == "reset":
            raise ConnectionError("Connection reset")
        if outcome == "error":
            raise Exception("Bad Request: chat write forbidden")
        mid = next(self._ids)
        self.screen[str(mid)] = text
        if outcome == "lost":
            raise tg_error.TimedOut("Timed out")
        self.receipts.append(str(mid))
        return _Sent(mid)

    async def edit_message_text(self, *, chat_id, message_id, text, **_kw):
        self.edits.append(str(message_id))
        self.screen[str(message_id)] = text
        return True

    async def delete_message(self, *, chat_id, message_id, **_kw):
        self.screen.pop(str(message_id), None)
        return True

    async def send_chat_action(self, **_kw):
        return True


def _rows_in(text: str, pattern: str) -> list[str]:
    return re.findall(pattern, text)


def _counts(bot: ScriptedBot, pattern: str) -> Counter:
    return Counter(_rows_in("\n".join(bot.screen.values()), pattern))


def _attempt_rows(bot: ScriptedBot, kinds: Collection[str], pattern: str, upto: int | None = None) -> set:
    return {row for outcome, text, _ in bot.attempts[:upto] if outcome in kinds for row in _rows_in(text, pattern)}


def _adapter(bot: ScriptedBot) -> TelegramAdapter:
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="fake-token"))
    adapter._bot = bot
    adapter._telegram_chat_outbound_slot_secs = 0.0  # pacing knob (see module docstring)
    return adapter


@contextlib.contextmanager
def _fresh_home():
    with tempfile.TemporaryDirectory() as home:
        token = set_hermes_home_override(home)
        try:
            yield
        finally:
            reset_hermes_home_override(token)


def _no_long_failure_runs(script: list) -> bool:
    """Fewer than five failures in a row: the carried lines are never given up (bounded retry)."""
    run = 0
    for outcome in script:
        run = run + 1 if outcome in FAILURES else 0
        if run >= 5:
            return False
    return True


# ── P1: the tool-progress bubble held over the cap behind a flood window ────────────────────────

STEP = r"build step (\d{3})"


async def _progress_run(script: list, n_lines: int, resets: int, ticks: int):
    bot = ScriptedBot(script, screen={"7": "held"})
    adapter = _adapter(bot)
    loop = GatewayTurnProgressMixin()
    loop._ctx = TurnContext(source=SessionSource(platform=Platform.TELEGRAM, chat_id="-1001"),
                            progress_grouping="grouped", progress_queue=queue.Queue(), _progress_metadata={})
    st_ = loop._progress_edit_state(adapter)
    st_.progress_msg_id, st_.flood_pending, st_.flood_until = "7", True, time.monotonic() + 60
    for i in range(n_lines):
        loop._progress_absorb(st_, f'💻 terminal: "build step {i:03d} running the long command here"')
    for _ in range(resets):  # content bubbles land while the window is still open
        loop._reset_progress_bubble(st_)
    st_.flood_until = 0.0  # the window closes while the agent keeps working
    for _ in range(ticks):
        await loop._deliver_flood_pending_progress(st_)
    return bot, st_


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])
@given(script=st.lists(st.sampled_from(OUTCOMES), max_size=10).filter(_no_long_failure_runs),
       n_lines=st.integers(1, 330), resets=st.integers(0, 3))
@example(script=["ok", "ok", "flood"], n_lines=160, resets=1)  # a continuation stays refused: no repost, one edit
@example(script=["flood"], n_lines=160, resets=1)  # the first message after the window is refused
@example(script=[], n_lines=160, resets=2)  # a second content bubble inside the window
@example(script=["error"], n_lines=160, resets=1)  # non-flood failures of the carried lines are retried
@example(script=["reset"], n_lines=160, resets=1)
def test_held_progress_bubble_is_delivered_once_after_the_window(script, n_lines, resets):
    with _fresh_home():
        bot, st_ = asyncio.run(_progress_run(script, n_lines, resets, ticks=len(script) + 10))
    shown = _counts(bot, STEP)
    every = {f"{i:03d}" for i in range(n_lines)}
    assert bot.edits == ["7"], "the closed bubble gets its owed edit exactly once"
    reposted = {row for row, n in shown.items() if n > 1}
    assert reposted <= _attempt_rows(bot, {"lost"}, STEP), f"re-posted without a timeout: {sorted(reposted)[:3]}"
    assert set(shown) <= every
    floods = [i for i, (outcome, _t, _ts) in enumerate(bot.attempts) if outcome == "flood"]
    if floods:
        first = floods[0]
        assert len(bot.attempts) == first + 1, "nothing fires into the flood window, no plain retry either"
        assert st_.flood_until >= bot.attempts[first][2] + PENALTY - 0.5, "the penalty is honoured"
        assert st_.flood_pending, "the refused lines stay owed"
    else:
        # Carried lines (a reset closed their bubble) are retried until they land; a fresh line of the
        # still-open bubble whose send failed may have landed, so the roll does not resend it.
        dropped = _attempt_rows(bot, FAILURES, STEP) if resets == 0 else set()
        assert every - set(shown) <= dropped, f"lines lost: {sorted(every - set(shown) - dropped)[:3]}"
        assert st_.owed_bubbles == [] and not (st_.flood_pending and st_.progress_lines), "nothing left owed"
    # No loop: every attempt is a group's first try or the retry of a failure.
    assert len(bot.attempts) <= n_lines // 40 + 2 + sum(outcome in FAILURES for outcome, _t, _ts in bot.attempts)


def test_carried_lines_are_given_up_after_bounded_failures():
    """Five failures in a row give one carried group up instead of retrying it forever."""
    with _fresh_home():
        bot, st_ = asyncio.run(_progress_run(["error"] * 9, 160, 1, ticks=20))
    assert len(bot.attempts) < 20 and not st_.flood_pending
    assert bot.edits == ["7"]


# ── P2: _edit_overflow_split against a reference walk of the continuation ladder ───────────────

ROW = r"row (\d+):"


def _content(n_rows: int, fenced: bool) -> str:
    body = "\n".join(f"row {i}: some plain words" for i in range(n_rows))
    return f"```text\n{body}\n```" if fenced else body


def _ladder(script: list, continuations: int, finalize: bool) -> tuple[list, int]:
    """Each continuation's fate and the send attempts consumed, from the documented rules: a receipt
    lands; ``lost``/``reset`` may be in the chat (never retried, the walk moves on); ``flood`` stops;
    ``anchor`` retries once without the reply; ``parse``/``error`` fall back to plain when finalizing."""
    pending, used, fates = list(script), 0, []
    landing = {"ok": "receipt", "lost": "lost", "reset": "reset", "flood": "flood"}

    def take() -> str:
        nonlocal used
        used += 1
        return pending.pop(0) if pending else "ok"

    for _ in range(continuations):
        fate = "stop"
        for markdown in ((True, False) if finalize else (False,)):
            outcome = take()
            if outcome == "anchor":
                fate = landing.get(take(), "stop")
                break
            if outcome in landing:
                fate = landing[outcome]
                break
            if not markdown:
                break
        fates.append(fate)
        if fate in ("flood", "stop"):
            break
    return fates, used


async def _split_run(script: list, n_rows: int, fenced: bool, finalize: bool, metadata):
    bot = ScriptedBot(script, screen={"100": "preview"})
    content = _content(n_rows, fenced)
    result = await _adapter(bot)._edit_overflow_split(CHAT, "100", content, finalize=finalize, metadata=metadata)
    return bot, content, result


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(script=st.lists(st.sampled_from(OUTCOMES), max_size=9), n_rows=st.integers(20, 720),
       fenced=st.booleans(), finalize=st.booleans(), metadata=st.sampled_from([None, {"thread_id": "77"}]))
@example(script=["ok", "error", "error"], n_rows=480, fenced=False, finalize=False, metadata={"thread_id": "77"})
@example(script=["ok", "flood"], n_rows=600, fenced=True, finalize=True, metadata=None)
@example(script=["lost", "ok"], n_rows=600, fenced=True, finalize=True, metadata=None)
def test_overflow_split_metadata_follows_the_script_prefix(script, n_rows, fenced, finalize, metadata):
    with _fresh_home():
        bot, content, result = asyncio.run(_split_run(script, n_rows, fenced, finalize, metadata))
    raw = result.raw_response or {}
    receipts = bot.receipts
    total = raw.get("total_chunks", 1 + len(result.continuation_message_ids))
    fates, used = _ladder(script, total - 1, finalize)
    assert len(bot.attempts) == used, (fates, [a[0] for a in bot.attempts])
    assert list(result.continuation_message_ids) == receipts
    assert fates.count("receipt") == len(receipts)
    last = receipts[-1] if receipts else "100"
    stopped = bool(fates) and fates[-1] in ("flood", "stop")
    uncertain = any(f in ("lost", "reset") for f in fates)
    assert result.success is (not stopped and not uncertain)
    assert str(result.message_id) == last
    if stopped or uncertain:
        assert raw["partial_overflow"] is True and raw["delivered_chunks"] == 1 + len(receipts)
        assert raw["last_message_id"] == last and raw["continuation_message_ids"] == tuple(receipts)
        assert bool(raw.get("delivery_uncertain")) is uncertain
    if stopped:
        flood = fates[-1] == "flood"
        assert result.retryable is True
        assert (result.retry_after == PENALTY) if flood else (result.error == "overflow_continuation_failed")
        assert ("undelivered_chunks" in raw) is (flood and finalize)
        if flood and finalize:
            assert len(raw["undelivered_chunks"]) == total - len(fates)
            assert raw["delivered_message_ids"] == ("100", *receipts)
    elif uncertain:
        assert raw["delivered_prefix"] == content
    shown = _counts(bot, ROW)
    assert not {row for row, n in shown.items() if n > 1}, "a row was posted twice"
    assert "0" in _rows_in(bot.screen["100"], ROW), "chunk 1 is edited into the existing message"
    unsent = _attempt_rows(bot, {"reset"}, ROW) - _attempt_rows(bot, {"ok", "lost"}, ROW)
    if not stopped:
        assert set(shown) == {str(i) for i in range(n_rows)} - unsent


# ── P3/P4: the stream consumer's final edit and fallback ─────────────────────────────────────

async def _final_run(script: list, n_rows: int, fenced: bool):
    bot = ScriptedBot(script, screen={"100": "preview"})
    consumer = GatewayStreamConsumer(_adapter(bot), CHAT, StreamConsumerConfig())
    content = _content(n_rows, fenced)
    consumer._message_id, consumer._last_sent_text = "100", "preview"
    consumer._accumulated = consumer._stream_ledger = content
    edited = await consumer._edit_existing(content, finalize=True, is_turn_final=True)
    edit_attempts = len(bot.attempts)
    bot.script = []  # the fallback's own sends land
    if not edited:
        await consumer._send_fallback_final(content)
    return bot, consumer, edited, edit_attempts


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(script=st.lists(st.sampled_from(OUTCOMES), max_size=8), n_rows=st.integers(180, 720), fenced=st.booleans())
@example(script=["lost"], n_rows=600, fenced=True)  # first
@example(script=["ok", "lost"], n_rows=600, fenced=True)  # middle
@example(script=["ok", "lost"], n_rows=400, fenced=True)  # last
@example(script=["ok", "ok", "lost"], n_rows=720, fenced=True)
@example(script=["parse", "lost"], n_rows=600, fenced=True)  # plain retry
@example(script=["anchor", "lost"], n_rows=600, fenced=True)  # no-reply retry
@example(script=["flood"], n_rows=600, fenced=False)
def test_final_reply_never_resends_a_continuation_that_may_have_landed(script, n_rows, fenced):
    with _fresh_home():
        bot, consumer, edited, edit_attempts = asyncio.run(_final_run(script, n_rows, fenced))
    fates = _walked(script, edit_attempts)
    uncertain = any(f in ("lost", "reset") for f in fates)
    assert consumer.delivery_uncertain is uncertain
    assert edited is (not uncertain and all(f == "receipt" for f in fates))
    if not edited:
        assert consumer.final_content_delivered is True
    if len(fates) >= 2 and fates[-1] in ("flood", "stop"):
        return  # P4: the known repeated-head defect (strict xfail below)
    shown = _counts(bot, ROW)
    every = [str(i) for i in range(n_rows)]
    unsent = _attempt_rows(bot, {"reset"}, ROW, edit_attempts)
    assert [row for row in every if shown[row] > 1] == [], "a row shows twice"
    assert {row for row in every if shown[row] == 0} == unsent, "only a maybe-landed continuation stays unsent"


def _walked(script: list, attempts: int) -> list:
    """The fates of the continuations the final edit walked: the shortest ladder that consumed exactly
    the send attempts the bot saw (the chunk count is the splitter's, not the test's)."""
    for k in itertools.count():
        fates, used = _ladder(script, k, True)
        if used >= attempts or (fates and fates[-1] in ("flood", "stop")):
            assert used == attempts, (fates, used, attempts)
            return fates
    raise AssertionError("unreachable")


@pytest.mark.xfail(strict=True, reason="production bug: after a continuation landed, a definitive failure "
                   "of a later one deletes only the newest continuation and resends the whole answer, so chunk 1 "
                   "shows twice (delivered_prefix drops the chunk-boundary newline, so it is not a prefix)")
@pytest.mark.parametrize("script", [["ok", "flood"], ["ok", "error", "error"], ["ok", "parse", "parse"]])
def test_a_later_continuation_failure_never_repeats_the_head(script):
    with _fresh_home():
        bot, _consumer, _edited, _n = asyncio.run(_final_run(script, 600, False))
    shown = _counts(bot, ROW)
    assert [row for row, n in shown.items() if n > 1] == []
