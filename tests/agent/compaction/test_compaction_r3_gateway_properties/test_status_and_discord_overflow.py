"""Zero-mock properties: chat status filtering with the ``compression.progress_notices`` opt-in, and
Discord oversized ``edit_message`` split-and-deliver.

Replaces ``tests/gateway/test_compression_progress_notices.py`` and all of
``tests/gateway/test_discord_edit_message_overflow.py`` except its PartialMessage threading test (see below).

Status filter (``gateway.run._prepare_gateway_status_message``): the gate is read from the profile's
REAL ``config.yaml`` (``_load_gateway_config`` -> ``load_user_config_effective``, cached on the file
signature). Every gate value lives in its own home directory under the isolated ``$HERMES_HOME`` and is
bound with ``set_hermes_home_override``, so no cache invalidation is needed and nothing is patched.
Properties: chat surfaces deliver exactly the routine compression progress (``ROUTINE_COMPRESSION_STATUS_
SAMPLES``, incl. the ``compacted`` completion edge) when the gate is on, never when it is off/absent;
unrelated noise (aux failure, retry/rate-limit chatter, unavailable aux provider, concurrent skip, the
would-grow refusal) stays suppressed regardless; the gate never changes arbitrary text; raw surfaces
(local, api_server, webhook, msgraph_webhook) are the identity (after strip).

Discord overflow (``DiscordAdapter.edit_message`` / ``_edit_overflow_split``): a real ``DiscordAdapter``.
Not compaction-related (it is the streaming-edit length contract, #27881) but kept zero-mock here because
these properties replace the legacy file's mock-backed tests. Properties over generated documents (multi-byte,
code fences, 1..~9k chars) x finalize x reference-capable target: every delivered chunk <= 2000 chars
and never ``...``-suffixed; short edits are in place; mid-stream never creates continuations; a final
oversized edit edits chunk 1 in place, threads chunks 2..N as replies to the previous chunk, returns the
last continuation id, and covers all content (chunk ``(i/N)`` markers, re-opened fences and whitespace
normalized away); the saturated-preview dedup matches a small reference model; reactive 50035 length
errors split, non-length 50035 errors fail.

Stand-ins (network boundary only, plain hand-written classes, no mock library):
- ``_Channel`` / ``_Target`` / ``_Sent`` / ``_Client`` stand for discord.py's channel, (partial)
  message and client network objects: they record ``edit``/``send`` and hand out ids.
- discord.py 2.7.1 is a lazily installed extra (``pm.ensure_import``), NOT part of the test environment.
  When it is importable, the real ``discord.HTTPException`` / ``discord.MessageReference`` are used and
  partial-message targets (no ``to_reference``, ids-built reference) are generated. When it is absent the
  adapter's ids-built reference cannot exist (``discord is None``), so those targets are not generated
  and the reactive error is the ``RuntimeError`` text the adapter parses. The legacy
  ``TestPartialMessageContinuationReferences`` (conftest-mocked ``discord``) stays the guard for that branch.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import gateway.run as gateway_run
from agent.compaction.conversation_compression import (
    COMPACTION_DONE_STATUS,
    COMPRESSION_REFUSED_WOULD_GROW_WARNING,
    ROUTINE_COMPRESSION_STATUS_SAMPLES,
)
from gateway.config import PlatformConfig
from gateway.run import _prepare_gateway_status_message
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from plugins.platforms.discord import adapter as discord_adapter_mod
from plugins.platforms.discord.adapter import DiscordAdapter
from tests.agent.compaction.test_gateway_compaction_controls_properties import _home

# --------------------------------------------------------------------------- status filter

CHAT_PLATFORMS = ("telegram", "discord")
RAW_PLATFORMS = ("local", "api_server", "webhook", "msgraph_webhook")
EVENT_KINDS = ("warn", "lifecycle", "compacted", "status")
NOISE = (
    "⚠ Auxiliary title generation failed: HTTP 400: Operation contains cybersecurity risk",
    "⏳ Retrying in 4.2s (attempt 1/3)...",
    "⏱️ Rate limited. Waiting 30.0s (attempt 2/3)...",
    "⚠️ Max retries (3) exhausted — trying fallback...",
    "⚠ Compression summary failed: upstream error. Inserted a fallback context marker.",
    "⚠ Configured auxiliary compression provider 'openai' is unavailable — context compression will drop "
    "middle turns without a summary. Check auxiliary.compression in config.yaml and reauthenticate that "
    "provider.",
    "⚠ Skipping concurrent compression — another path is already compressing this session. Will retry "
    "after it finishes.",
    COMPRESSION_REFUSED_WOULD_GROW_WARNING,
)
# Gate value -> whether it opens the gate.  ``_ABSENT`` writes no key at all (the default).
_ABSENT = object()
GATES: tuple[tuple[Any, bool], ...] = (
    (True, True),
    ("on", True),
    (False, False),
    (_ABSENT, False),
)

_noise = st.one_of(
    st.sampled_from(NOISE),
    st.builds(
        "⏳ Retrying in {:.1f}s (attempt {}/{})...".format,
        st.floats(0.1, 99, allow_nan=False),
        st.integers(1, 9),
        st.integers(1, 9),
    ),
    st.builds(
        "⏱️ Rate limited. Waiting {:.1f}s (attempt {}/{})...".format,
        st.floats(0.1, 99, allow_nan=False),
        st.integers(1, 9),
        st.integers(1, 9),
    ),
    st.builds(
        "⚠ Auxiliary {} failed: {}".format,
        st.sampled_from(["vision", "title generation"]),
        st.text(min_size=1, max_size=20),
    ),
)
_messages = st.one_of(
    st.tuples(st.just("routine"), st.sampled_from(ROUTINE_COMPRESSION_STATUS_SAMPLES)),
    st.tuples(st.just("noise"), _noise),
    st.tuples(st.just("text"), st.text(max_size=80)),
)


@contextlib.contextmanager
def _gate_homes() -> Iterator[dict[int, Path]]:
    """One real profile home per gate value (each its own config.yaml), under the isolated HERMES_HOME."""
    homes: dict[int, Path] = {}
    for index, (value, _opens) in enumerate(GATES):
        home = _home() / f"gate-{index}"
        home.mkdir(parents=True, exist_ok=True)
        compression = {} if value is _ABSENT else {"progress_notices": value}
        (home / "config.yaml").write_text(
            json.dumps({"compression": compression}), encoding="utf-8"
        )
        homes[index] = home
    yield homes


def _status(home: Path, platform: str, kind: str, message: str) -> str | None:
    token = set_hermes_home_override(home)
    try:
        return _prepare_gateway_status_message(platform, kind, message)
    finally:
        reset_hermes_home_override(token)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    platform=st.sampled_from(CHAT_PLATFORMS + RAW_PLATFORMS),
    kind=st.sampled_from(EVENT_KINDS),
    drawn=_messages,
    gate=st.integers(0, len(GATES) - 1),
)
@example(
    platform="telegram",
    kind="compacted",
    drawn=("routine", COMPACTION_DONE_STATUS),
    gate=0,
)
@example(
    platform="discord",
    kind="compacted",
    drawn=("routine", COMPACTION_DONE_STATUS),
    gate=3,
)
@example(
    platform="discord",
    kind="warn",
    drawn=("noise", COMPRESSION_REFUSED_WOULD_GROW_WARNING),
    gate=0,
)
@example(
    platform="msgraph_webhook", kind="lifecycle", drawn=("noise", NOISE[0]), gate=0
)
@example(
    platform="msgraph_webhook",
    kind="lifecycle",
    drawn=("routine", ROUTINE_COMPRESSION_STATUS_SAMPLES[0]),
    gate=3,
)
def test_status_filter_delivers_exactly_opted_in_compression_progress(
    platform, kind, drawn, gate
):
    source, message = drawn
    gate_opens = GATES[gate][1]
    with _gate_homes() as homes:
        got = _status(homes[gate], platform, kind, message)
        if platform in RAW_PLATFORMS:
            # Programmatic surfaces keep raw text whatever the gate says.
            assert got == (message.strip() or None)
        elif source == "routine":
            assert got == (message if gate_opens else None)
        elif source == "noise":
            assert got is None, (
                f"non-progress noise leaked through the opt-in: {message!r}"
            )
        else:
            # The gate is scoped to compression progress: it never changes other text.
            closed = _status(homes[3], platform, kind, message)
            assert got == closed


def test_gate_opens_every_routine_sample_on_every_chat_platform():
    """Coupling guard: every template sample is in the progress regex AND is delivered when opted in."""
    with _gate_homes() as homes:
        for message in ROUTINE_COMPRESSION_STATUS_SAMPLES:
            assert gateway_run._COMPRESSION_PROGRESS_STATUS_RE.search(message), message
            for platform in CHAT_PLATFORMS:
                assert _status(homes[0], platform, "lifecycle", message) == message
                assert _status(homes[2], platform, "lifecycle", message) is None


# --------------------------------------------------------------------------- discord overflow

MAX = DiscordAdapter.MAX_MESSAGE_LENGTH
_REAL_DISCORD = discord_adapter_mod.discord
_CHANNEL_ID = 555
_TARGET_ID = 42
_MARKER_RE = re.compile(r" \(\d+/\d+\)$")
_LENGTH_TEXT = "400 Bad Request (error code: 50035): Invalid Form Body\nIn content: Must be 2000 or fewer in length."
_OTHER_50035_TEXT = "400 Bad Request (error code: 50035): Invalid Form Body\nIn message_reference: Cannot reply to a system message"


class _Ref:
    """What a hand-written message's ``to_reference`` returns (stands for discord.MessageReference)."""

    def __init__(self, message_id: int) -> None:
        self.message_id = message_id


class _Target:
    """The edited message as ``channel.get_partial_message`` returns it: a partial message (no
    ``to_reference``). ``fail_once`` raises that exception on the first edit (server rejection)."""

    def __init__(self, log: list[str], fail_once: BaseException | None = None) -> None:
        self.id = _TARGET_ID
        self.log = log
        self.fail_once = fail_once

    async def edit(self, *, content: str) -> None:
        if self.fail_once is not None:
            err, self.fail_once = self.fail_once, None
            raise err
        self.log.append(content)


class _RefTarget(_Target):
    def to_reference(self, *, fail_if_not_exists: bool = True) -> _Ref:
        return _Ref(self.id)


class _Sent:
    """A message returned by ``channel.send`` (full messages can build their own reference)."""

    def __init__(self, message_id: int) -> None:
        self.id = message_id

    def to_reference(self, *, fail_if_not_exists: bool = True) -> _Ref:
        return _Ref(self.id)


class _Channel:
    guild = None

    def __init__(self, target: _Target) -> None:
        self.id = _CHANNEL_ID
        self.target = target
        self.sends: list[tuple[str, Any]] = []

    def get_partial_message(self, message_id: int) -> _Target:
        assert message_id == self.target.id
        return self.target

    async def send(self, *, content: str, reference: Any = None) -> _Sent:
        self.sends.append((content, reference))
        return _Sent(9000 + len(self.sends))


class _Client:
    def __init__(self, channel: _Channel) -> None:
        self.channel = channel

    def get_channel(self, channel_id: int) -> _Channel | None:
        return self.channel if channel_id == _CHANNEL_ID else None

    async def fetch_channel(self, channel_id: int) -> _Channel:
        raise LookupError(channel_id)


def _wire(
    *, ref_capable: bool, fail_once: BaseException | None = None
) -> tuple[DiscordAdapter, _Channel, list[str]]:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    edits: list[str] = []
    target = (_RefTarget if ref_capable else _Target)(edits, fail_once)
    channel = _Channel(target)
    adapter._client = _Client(channel)
    return adapter, channel, edits


def _edit(adapter: DiscordAdapter, text: str, finalize: bool):
    return asyncio.run(
        adapter.edit_message(str(_CHANNEL_ID), str(_TARGET_ID), text, finalize=finalize)
    )


def _norm(chunks: list[str]) -> str:
    """Joined visible content with chunk markers, re-opened fences and whitespace removed."""
    return re.sub(r"[\s`]", "", "".join(_MARKER_RE.sub("", c) for c in chunks))


def _http_error(text: str, *, length: bool) -> BaseException:
    if _REAL_DISCORD is None:
        return RuntimeError(text)

    class _Response:  # the aiohttp response HTTPException reads status/reason from
        status, reason = 400, "Bad Request"

    field = "content" if length else "message_reference"
    detail = (
        "Must be 2000 or fewer in length."
        if length
        else "Cannot reply to a system message"
    )
    body = {
        "code": 50035,
        "message": "Invalid Form Body",
        "errors": {field: {"_errors": [{"code": "X", "message": detail}]}},
    }
    return _REAL_DISCORD.HTTPException(_Response(), body)


_ALPHA = "abcxyz0189 é漢🙂\n"
_piece = st.text(alphabet=_ALPHA, min_size=1, max_size=24).filter(str.strip)


@st.composite
def _documents(draw) -> str:
    """1..~9k chars: repeated multi-byte pieces, optionally with a bare code fence spanning chunks."""
    body = draw(_piece) * draw(st.integers(1, 320))
    if draw(st.booleans()):
        cut = draw(st.integers(0, len(body)))
        code = draw(_piece) * draw(st.integers(1, 160))
        body = f"{body[:cut]}\n```\n{code}\n```\n{body[cut:]}"
    return body + " END_MARKER"


_ref_capable = st.booleans() if _REAL_DISCORD is not None else st.just(True)


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.large_base_example],
)
@given(text=_documents(), finalize=st.booleans(), ref_capable=_ref_capable)
@example(text="short reply", finalize=False, ref_capable=True)
@example(text="p" * 6000, finalize=False, ref_capable=True)
@example(text="q" * 6000, finalize=True, ref_capable=True)
@example(text="a" * 5000 + "END_MARKER_XYZ", finalize=True, ref_capable=True)
def test_edit_message_overflow_contract(text, finalize, ref_capable):
    adapter, channel, edits = _wire(ref_capable=ref_capable)
    result = _edit(adapter, text, finalize)
    sent = [content for content, _ref in channel.sends]

    assert result.success is True, result.error
    for chunk in edits + sent:
        assert len(chunk) <= MAX
        assert not chunk.endswith("...")
    assert len(edits) == 1, "chunk 1 is always edited in place exactly once"

    if len(text) <= MAX:
        assert edits == [text] and sent == []
        assert (
            result.message_id == str(_TARGET_ID)
            and result.continuation_message_ids == ()
        )
    elif not finalize:
        # Mid-stream: a one-message preview in place; never a continuation (no re-split loop).
        assert sent == []
        assert (
            result.message_id == str(_TARGET_ID)
            and result.continuation_message_ids == ()
        )
        assert _norm(text).startswith(_norm(edits)) and _norm(edits)
    else:
        conts = result.continuation_message_ids
        assert conts and len(conts) == len(sent)
        assert list(conts) == [str(9000 + i) for i in range(1, len(sent) + 1)]
        assert result.message_id == conts[-1]
        assert _norm(edits + sent) == _norm(text), "final split must deliver every byte"
        assert _MARKER_RE.sub("", sent[-1]).rstrip().endswith(text.rstrip()[-10:]), (
            "the tail must survive"
        )
        # Each continuation replies to the previous visible chunk.
        previous = [_TARGET_ID] + [int(c) for c in conts[:-1]]
        for (_content, reference), anchor in zip(channel.sends, previous, strict=True):
            assert reference is not None, "continuation lost its reply reference"
            assert reference.message_id == anchor
        if not ref_capable:
            first = channel.sends[0][1]
            assert isinstance(first, _REAL_DISCORD.MessageReference)
            assert first.channel_id == _CHANNEL_ID


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    unit=st.text(alphabet="xyé漢🙂 ", min_size=1, max_size=3).filter(str.strip),
    lengths=st.lists(st.integers(1, 3000), min_size=1, max_size=8),
)
@example(unit="x", lengths=[2500, 3000, 3500, 4000, 4500])
@example(unit="x", lengths=[2500, 2500, 1500, 2500])
def test_saturated_preview_dedup_matches_model(unit, lengths):
    """Streaming edits of one growing/shrinking document: an oversized preview is sent unless it equals
    the last delivered saturated preview (an under-cap edit clears saturation); finalize always delivers."""
    doc = unit * 9000
    texts = [doc[: n * 2] for n in lengths]  # up to 6000 chars
    adapter, channel, edits = _wire(ref_capable=True)
    expected: list[str] = []
    last_saturated: str | None = None
    for text in texts:
        result = _edit(adapter, text, False)
        assert result.success is True and result.message_id == str(_TARGET_ID)
        if len(text) > MAX:
            preview = DiscordAdapter.truncate_message(text, MAX)[0]
            if preview != last_saturated:
                expected.append(preview)
            last_saturated = preview
        else:
            expected.append(text)
            last_saturated = None
    assert edits == expected
    assert channel.sends == []
    before = len(edits)
    final = _edit(adapter, texts[-1], True)
    assert final.success is True
    assert len(edits) == before + 1, (
        "finalize always delivers, even an identical saturated preview"
    )
    if len(texts[-1]) > MAX:
        assert (
            final.continuation_message_ids
            and final.message_id == final.continuation_message_ids[-1]
        )


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    text=st.text(alphabet=_ALPHA, min_size=1, max_size=MAX).filter(str.strip),
    finalize=st.booleans(),
    error=st.sampled_from(["length", "other_50035", "unrelated"]),
)
@example(text="u" * 1500, finalize=True, error="length")
def test_reactive_server_rejection(text, finalize, error):
    """A pre-flight-sized edit rejected by the server: 50035 length errors recover (split on finalize,
    truncated re-edit mid-stream); any other error fails the edit without continuations."""
    failure = {
        "length": _http_error(_LENGTH_TEXT, length=True),
        "other_50035": _http_error(_OTHER_50035_TEXT, length=False),
        "unrelated": RuntimeError("503 Service Unavailable"),
    }[error]
    adapter, channel, edits = _wire(ref_capable=True, fail_once=failure)
    result = _edit(adapter, text, finalize)
    assert channel.sends == []
    if error == "length":
        assert result.success is True, result.error
        assert result.message_id == str(_TARGET_ID)
        assert edits == [text], "the recovery re-edit delivers the content"
    else:
        assert result.success is False
        assert edits == []


@given(
    prefix=st.text(max_size=20),
    phrase=st.sampled_from(
        [
            "Must be 2000 or fewer in length.",
            "must be 4000 OR FEWER IN LENGTH",
            "2000 or fewer",
        ]
    ),
    other=st.sampled_from(
        ["Cannot reply to a system message", "Invalid emoji", "Unknown field"]
    ),
)
def test_length_overflow_classifier(prefix, phrase, other):
    code = "400 Bad Request (error code: 50035): Invalid Form Body\n"
    assert (
        DiscordAdapter._is_length_overflow_error(
            RuntimeError(f"{prefix}{code}In content: {phrase}")
        )
        is True
    )
    assert (
        DiscordAdapter._is_length_overflow_error(
            RuntimeError(f"{prefix}{code}In x: {other}")
        )
        is False
    )
    assert (
        DiscordAdapter._is_length_overflow_error(
            RuntimeError(f"{prefix}In content: {phrase}")
        )
        is False
    )
    assert (
        DiscordAdapter._is_length_overflow_error(_http_error(_LENGTH_TEXT, length=True))
        is True
    )
    assert (
        DiscordAdapter._is_length_overflow_error(
            _http_error(_OTHER_50035_TEXT, length=False)
        )
        is False
    )


@pytest.mark.skipif(
    _REAL_DISCORD is None,
    reason="discord.py extra not installed: no ids-built reference",
)
def test_partial_target_threads_continuations_by_ids():
    adapter, channel, _edits = _wire(ref_capable=False)
    result = _edit(adapter, "chunk alpha " * 600, True)
    assert result.success is True and channel.sends
    assert all(reference is not None for _content, reference in channel.sends)
    assert channel.sends[0][1].message_id == _TARGET_ID
