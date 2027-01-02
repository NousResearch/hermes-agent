"""Regression tests for the Argus Kanban ``argus:`` Telegram callback handler.

Why this file exists
--------------------
David confirmed Approve and Decline on the live Argus approval card did
nothing — the running Argus gateway had been started **before** the
``argus:`` branch was added to
``plugins/platforms/telegram/adapter.py::_handle_callback_query``, so its
in-memory adapter had no handler for the prefix. The tap reached the
callback query, hit the fallthrough ``if not data.startswith("update_prompt:"):
return`` and was silently dropped. This file mirrors the equivalent
``pk:`` regression suite (``test_pk_callback_regression.py``) and pins
four contracts:

1.  ``_handle_callback_query`` routes ``argus:<verdict>:<task_id>`` to
    ``_handle_argus_callback`` (no fallthrough, no silent drop).
2.  Approve and Decline both fire ``query.answer(...)`` and
    ``query.edit_message_text(...)`` so the operator sees a toast and
    the card text changes in place — not a perpetual spinner.
3.  Approve unblocks the card (operator's intent: clear the alert). A
    Decline MUST surface in the ``unblocked=False`` state — the block
    stays so the owner can act on it. This is the Argus-specific
    policy that distinguishes ``argus:`` from ``pk:``.
4.  The fall-through dispatch path does NOT route ``pk:`` to the argus
    handler nor ``argus:`` to the pk: handler — each prefix goes to its
    own dedicated handler.

When this file fails after a code change, the most likely cause is a
gateway restart gap (the running Argus gateway is still on the old
adapter code). Restart with ``hermes --profile argus gateway restart``
and re-run.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Repo + Telegram mock wiring (mirrors test_pk_callback_regression.py)
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _ensure_telegram_mock():
    if "telegram" in sys.modules and hasattr(sys.modules["telegram"], "__file__"):
        return
    mod = MagicMock()
    mod.ext.ContextTypes.DEFAULT_TYPE = type(None)
    mod.constants.ParseMode.MARKDOWN = "Markdown"
    mod.constants.ParseMode.MARKDOWN_V2 = "MarkdownV2"
    mod.constants.ParseMode.HTML = "HTML"
    mod.constants.ChatType.PRIVATE = "private"
    mod.constants.ChatType.GROUP = "group"
    mod.constants.ChatType.SUPERGROUP = "supergroup"
    mod.constants.ChatType.CHANNEL = "channel"
    mod.error.NetworkError = type("NetworkError", (OSError,), {})
    mod.error.TimedOut = type("TimedOut", (OSError,), {})
    mod.error.BadRequest = type("BadRequest", (Exception,), {})
    for name in ("telegram", "telegram.ext", "telegram.constants", "telegram.request"):
        sys.modules.setdefault(name, mod)
    sys.modules.setdefault("telegram.error", mod.error)


_ensure_telegram_mock()

from plugins.platforms.telegram.adapter import TelegramAdapter  # noqa: E402
from gateway.config import Platform, PlatformConfig  # noqa: E402


DAVID_ID = "8783461241"


def _make_adapter() -> TelegramAdapter:
    """Build a TelegramAdapter via the real constructor. The existing
    ``tests/gateway/test_telegram_approval_buttons.py`` pattern — using
    ``object.__new__`` and skipping the constructor — leaves
    ``self.platform`` unset, which makes the ``self.name`` property blow
    up the moment any log message fires during an argus: callback.
    """
    config = PlatformConfig(enabled=True, token="test-token")
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    adapter._message_handler = None  # exercises the env-only auth fallback
    adapter._notifications_mode = "important"
    return adapter


def _make_query(data: str, *, caller_id: str = DAVID_ID, name: str = "David") -> MagicMock:
    """Build a CallbackQuery shim with the bits _handle_argus_callback touches."""
    query = MagicMock()
    query.data = data
    query.message = MagicMock()
    query.message.chat_id = 12345
    query.message.message_id = 555
    query.message.message_thread_id = None
    query.message.chat = MagicMock()
    query.message.chat.type = "private"
    query.from_user = MagicMock()
    query.from_user.id = int(caller_id)
    query.from_user.first_name = name
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    return query


# ===========================================================================
# 1. Routing: argus: must NOT fall through to silent drop
# ===========================================================================
class TestArgusRouting:
    """The fix for this task was inserting an ``argus:`` branch before the
    ``if not data.startswith("update_prompt:"): return`` fallthrough — right
    next to the parallel ``pk:`` branch. Pin the routing so a future refactor
    cannot silently re-introduce the bug."""

    def test_argus_handler_method_exists_on_adapter(self):
        """``_handle_argus_callback`` must exist as a coroutine method."""
        assert hasattr(TelegramAdapter, "_handle_argus_callback"), (
            "TelegramAdapter._handle_argus_callback is missing — adapter has no "
            "argus: handler. Re-add the argus: branch in _handle_callback_query "
            "BEFORE the fallthrough."
        )
        assert callable(TelegramAdapter._handle_argus_callback)

    @pytest.mark.asyncio
    async def test_argus_callback_invokes_argus_handler_with_parsed_data(self):
        """An argus: tap from David (passes the global auth gate) MUST reach
        the helper. We assert by patching _handle_argus_callback to record
        its arguments; if the fallthrough eats the callback, the patch is
        never called and we fail loudly."""
        adapter = _make_adapter()
        query = _make_query("argus:approve:t_argus_route_001")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch.object(
                adapter, "_handle_argus_callback", new=AsyncMock()
            ) as mock_handler:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_handler.assert_awaited_once()
        args = mock_handler.await_args.args
        assert args[0] is query
        assert args[1] == "argus:approve:t_argus_route_001"

    @pytest.mark.asyncio
    async def test_unrelated_prefix_does_not_trigger_argus_handler(self):
        """Sanity guard: only argus: callbacks route to _handle_argus_callback.
        Catches accidental over-matching of the prefix."""
        adapter = _make_adapter()
        query = _make_query("totally-unrelated:42")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch.object(
                adapter, "_handle_argus_callback", new=AsyncMock()
            ) as mock_handler:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_handler.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.skip(
        "pk: (prometheus) lane is not implemented yet — blocked on Kanban "
        "t_72886617; re-enable when _handle_pk_callback lands on the adapter"
    )
    async def test_argus_does_not_dispatch_to_pk_handler(self):
        """The argus: branch must be wired to its OWN handler so pk: traffic
        does not accidentally trigger argus behavior (or vice versa)."""
        adapter = _make_adapter()
        query = _make_query("argus:approve:t_argus_isolation_001")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch.object(
                adapter, "_handle_pk_callback", new=AsyncMock()
            ) as mock_pk, patch.object(
                adapter, "_handle_argus_callback", new=AsyncMock()
            ) as mock_argus, patch(
                "tools.kanban_callback.apply_argus_decision",
                return_value={"commented": True, "unblocked": True,
                              "decision": "approve"},
            ):
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_argus.assert_awaited_once()
        mock_pk.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.skip(
        "pk: (prometheus) lane is not implemented yet — blocked on Kanban "
        "t_72886617; re-enable when _handle_pk_callback lands on the adapter"
    )
    async def test_pk_does_not_dispatch_to_argus_handler(self):
        """Symmetric isolation: pk: traffic must NOT trigger argus."""
        adapter = _make_adapter()
        query = _make_query(f"pk:t_pk_isolation_001:approve:{DAVID_ID}")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch.object(
                adapter, "_handle_pk_callback", new=AsyncMock()
            ) as mock_pk, patch.object(
                adapter, "_handle_argus_callback", new=AsyncMock()
            ) as mock_argus, patch(
                "tools.kanban_callback.apply_prometheus_decision",
                return_value={"commented": True, "unblocked": True,
                              "decision": "approve"},
            ):
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_pk.assert_awaited_once()
        mock_argus.assert_not_called()


# ===========================================================================
# 2. Approval + Declination: must ack and edit (no perpetual spinner)
# ===========================================================================
class TestArgusApprovalAcknowledgement:
    """The task acceptance criterion says: tap produces Telegram
    acknowledgement/message edit. Both Approve and Decline MUST fire
    ``query.answer()`` (toast) and ``query.edit_message_text()`` (in-place
    rewrite with the decision by name)."""

    @pytest.mark.asyncio
    async def test_approve_produces_ack_and_edit(self):
        adapter = _make_adapter()
        query = _make_query("argus:approve:t_argus_ack_001")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch(
                "tools.kanban_callback.apply_argus_decision",
                return_value={"commented": True, "unblocked": True,
                              "decision": "approve"},
            ):
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        query.answer.assert_awaited_once()
        ack_text = query.answer.await_args.kwargs["text"]
        assert "Approved" in ack_text, (
            f"ack toast must include 'Approved' for approve taps, got: {ack_text!r}"
        )

        query.edit_message_text.assert_awaited_once()
        kwargs = query.edit_message_text.await_args.kwargs
        assert kwargs.get("reply_markup") is None, (
            "edit_message_text must strip reply_markup so a second tap "
            "cannot re-fire the same approval"
        )
        edit_text = kwargs["text"]
        assert "Approved" in edit_text
        assert "David" in edit_text, "edit text must name the operator"

    @pytest.mark.asyncio
    async def test_reject_produces_ack_and_edit(self):
        adapter = _make_adapter()
        query = _make_query("argus:reject:t_argus_ack_002")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch(
                "tools.kanban_callback.apply_argus_decision",
                return_value={"commented": True, "unblocked": False,
                              "decision": "reject", "reason": "argus policy"},
            ):
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        query.answer.assert_awaited_once()
        ack_text = query.answer.await_args.kwargs["text"]
        assert "Declined" in ack_text

        query.edit_message_text.assert_awaited_once()
        kwargs = query.edit_message_text.await_args.kwargs
        assert kwargs.get("reply_markup") is None
        edit_text = kwargs["text"]
        assert "Declined" in edit_text
        assert "David" in edit_text
        # The edit text must surface that the block is kept so the
        # operator does not think the card moved.
        assert "blocker" in edit_text.lower() or "kept" in edit_text.lower() or "remains blocked" in edit_text.lower()


# ===========================================================================
# 3. Argus policy: reject must NOT auto-unblock
# ===========================================================================
class TestArgusRejectPolicy:
    """The Argus approval pipeline is different from the Prometheus one
    in a load-bearing way: a reject deliberately leaves the block in
    place. The adapter must reflect that distinction in the rendered
    message so the operator does not think the card moved."""

    @pytest.mark.asyncio
    async def test_approve_unblocks_invokes_helper_with_approve(self):
        adapter = _make_adapter()
        query = _make_query("argus:approve:t_argus_policy_001")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch(
                "tools.kanban_callback.apply_argus_decision",
                return_value={"commented": True, "unblocked": True,
                              "decision": "approve"},
            ) as mock_apply:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_apply.assert_called_once()
        # The decision passed to the helper must be exactly "approve".
        kwargs = mock_apply.call_args.kwargs
        args = mock_apply.call_args.args
        assert args[0] == "t_argus_policy_001"
        assert args[1] == "approve"
        assert "actor" in kwargs  # operator name threaded into the helper

    @pytest.mark.asyncio
    async def test_reject_invokes_helper_with_reject(self):
        """Even though reject does not unblock, the helper still needs to
        be invoked so a kanban audit comment lands. The adapter must
        call the helper with decision='reject'."""
        adapter = _make_adapter()
        query = _make_query("argus:reject:t_argus_policy_002")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch(
                "tools.kanban_callback.apply_argus_decision",
                return_value={"commented": True, "unblocked": False,
                              "decision": "reject", "reason": "argus policy"},
            ) as mock_apply:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_apply.assert_called_once()
        args = mock_apply.call_args.args
        assert args[0] == "t_argus_policy_002"
        assert args[1] == "reject"

    @pytest.mark.asyncio
    async def test_approve_when_helper_says_no_unblock_surfaces_warning(self):
        """If the helper returns unblocked=False even on an approve tap
        (e.g. card was already moved, race, DB issue), the adapter must
        NOT claim a green approval. The toast/edit must surface the reason."""
        adapter = _make_adapter()
        query = _make_query("argus:approve:t_argus_policy_003")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch(
                "tools.kanban_callback.apply_argus_decision",
                return_value={"commented": True, "unblocked": False,
                              "decision": "approve", "reason": "card is no longer blocked"},
            ):
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        ack_text = query.answer.await_args.kwargs["text"]
        edit_text = query.edit_message_text.await_args.kwargs["text"]
        # The toast MUST surface the "not unblocked" warning so the operator
        # does not think the card moved. The label is "⚠️ Approved — not
        # unblocked" — the word "Approved" appears, but it is qualified by
        # the warning, which is the honest UX.
        assert "not unblocked" in ack_text.lower(), (
            f"approve tap with unblocked=False must surface the warning; "
            f"got: {ack_text!r}"
        )
        assert "card is no longer blocked" in edit_text, (
            f"edit text must surface the reason; got: {edit_text!r}"
        )
        # And the edit MUST include the warning qualifier too.
        assert "not unblocked" in edit_text.lower()


# ===========================================================================
# 4. Authorization: global auth gate only (no DavidID pin for argus:)
# ===========================================================================
class TestArgusAuthorization:
    """The argus: callback is 3-tuple (no DavidID pin). The global
    ``_is_callback_user_authorized`` auth gate is the sole operator check."""

    @pytest.mark.asyncio
    async def test_unauthorized_caller_blocked_with_no_apply(self):
        adapter = _make_adapter()
        query = _make_query(
            "argus:approve:t_argus_auth_001",
            caller_id="222", name="Mallory",
        )

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": ""}):
            with patch(
                "tools.kanban_callback.apply_argus_decision"
            ) as mock_apply:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_apply.assert_not_called()
        query.answer.assert_awaited_once()
        # The denial is the adapter's standard unauthorized-callback toast
        # (same one every picker uses), not an argus-specific string.
        assert "allowed list" in (
            query.answer.await_args.kwargs["text"].lower()
        )
        # And the message must NOT be edited — the card stays live for the
        # authorized operator to tap.
        query.edit_message_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_authorized_caller_passes_through(self):
        """A caller in the allowlist must reach the helper."""
        adapter = _make_adapter()
        query = _make_query("argus:approve:t_argus_auth_002")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch(
                "tools.kanban_callback.apply_argus_decision",
                return_value={"commented": True, "unblocked": True,
                              "decision": "approve"},
            ) as mock_apply:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_apply.assert_called_once()

    @pytest.mark.asyncio
    async def test_invalid_callback_data_rejected_with_no_apply(self):
        """Malformed callback data (wrong number of segments, bad verb)
        must not reach the helper."""
        adapter = _make_adapter()
        for bad in (
            "argus:approve",                # missing task_id
            "argus:approve:t_x:extra",      # too many segments
            "argus:yolo:t_invalid_001",     # bad verb
            "argus::t_invalid_002",         # empty verb
        ):
            query = _make_query(bad)
            with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
                with patch(
                    "tools.kanban_callback.apply_argus_decision"
                ) as mock_apply:
                    update = MagicMock()
                    update.callback_query = query
                    await adapter._handle_callback_query(update, MagicMock())

            mock_apply.assert_not_called()
            query.answer.assert_awaited_once()


# ===========================================================================
# 5. Durable evidence: the real subprocess path writes a kanban comment
# ===========================================================================
class TestArgusDurableDecisionEvidence:
    """The task explicitly says: 'Do not claim success from sendMessage
    alone.' Tap success requires durable evidence on the kanban card. This
    test exercises the real hermes kanban CLI (no mocks) to prove the
    apply_argus_decision round-trip writes a comment and, for approve,
    unblocks the card.

    Skip if hermes CLI is not on PATH; this test is the production
    sentinel, not the unit test."""

    HERMES_BIN_CANDIDATES = (
        "/home/leedt/.hermes/hermes-agent/.venv/bin/hermes",
        "/home/leedt/.hermes/hermes-agent/venv/bin/hermes",
        os.path.expanduser("~/.local/bin/hermes"),
        "/usr/local/bin/hermes",
    )

    @pytest.fixture
    def hermes_bin(self):
        for candidate in self.HERMES_BIN_CANDIDATES:
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        pytest.skip("hermes CLI not found; cannot run real round-trip test")

    def _run(self, hermes_bin: str, *args: str) -> subprocess.CompletedProcess:
        # Scrub worker/gateway fence markers so the CLI mutates the board the
        # same way the gateway's callback path does (mirrors
        # tools.kanban_callback._WORKER_ENV_KEYS).
        from tools.kanban_callback import _WORKER_ENV_KEYS

        env = os.environ.copy()
        for key in _WORKER_ENV_KEYS:
            env.pop(key, None)
        return subprocess.run(
            [hermes_bin, "kanban", "--board", "default", *args],
            capture_output=True, text=True, timeout=20, env=env,
        )

    def test_real_subprocess_approve_round_trip_writes_comment_and_unblocks(
        self, hermes_bin, tmp_path,
    ):
        """Provision a throwaway blocked task, run apply_argus_decision
        against the real hermes CLI with decision='approve', then assert
        the task moved out of blocked and a Telegram-authored comment
        landed. Cleans up after itself."""
        from tools import kanban_callback

        title = f"argus regression test {os.getpid()}-{tmp_path.name}"
        body_text = (
            "owner=argus: argus regression test, will be approved by apply_"
            "argus_decision to prove the real subprocess round-trip."
        )
        create_proc = self._run(hermes_bin, "create", title, "--body", body_text)
        if create_proc.returncode != 0:
            pytest.skip(
                f"hermes kanban create unavailable: rc={create_proc.returncode} "
                f"stderr={create_proc.stderr.strip()[:200]}"
            )
        match = re.search(r"(t_[a-f0-9]+)", create_proc.stdout)
        assert match, f"could not parse task id from create output: {create_proc.stdout!r}"
        task_id = match.group(1)

        try:
            block_proc = self._run(hermes_bin, "block", task_id, "argus regression")
            assert block_proc.returncode == 0, (
                f"block failed: rc={block_proc.returncode} stderr={block_proc.stderr}"
            )

            outcome = kanban_callback.apply_argus_decision(
                task_id, "approve", actor="argus-regression-test",
            )

            assert outcome["unblocked"] is True, (
                f"apply_argus_decision did not unblock the card: {outcome}"
            )
            assert outcome["decision"] == "approve"

            show_proc = self._run(hermes_bin, "show", task_id)
            assert show_proc.returncode == 0
            assert "blocked" not in show_proc.stdout.lower().split("status", 1)[-1][:200].lower(), (
                f"card still appears blocked after apply: {show_proc.stdout[:500]}"
            )

            comments_proc = self._run(hermes_bin, "comments", task_id)
            if comments_proc.returncode == 0:
                assert "telegram:argus:argus-regression-test" in comments_proc.stdout or (
                    "Approved" in comments_proc.stdout
                ), (
                    f"kanban comment missing telegram:argus:argus-regression-test "
                    f"or 'Approved' marker; got: {comments_proc.stdout[:500]}"
                )
        finally:
            self._run(hermes_bin, "archive", task_id)

    def test_real_subprocess_reject_round_trip_writes_comment_only(
        self, hermes_bin, tmp_path,
    ):
        """The Argus-specific policy contract: a reject must NOT unblock
        the card. This test provisions a blocked task, calls reject, then
        asserts the card is STILL blocked (the comment landed but the
        block did not move)."""
        from tools import kanban_callback

        title = f"argus reject regression test {os.getpid()}-{tmp_path.name}"
        body_text = (
            "owner=argus: argus reject regression test, will be rejected "
            "(not auto-unblocked) by apply_argus_decision."
        )
        create_proc = self._run(hermes_bin, "create", title, "--body", body_text)
        if create_proc.returncode != 0:
            pytest.skip(
                f"hermes kanban create unavailable: rc={create_proc.returncode} "
                f"stderr={create_proc.stderr.strip()[:200]}"
            )
        match = re.search(r"(t_[a-f0-9]+)", create_proc.stdout)
        assert match, f"could not parse task id from create output: {create_proc.stdout!r}"
        task_id = match.group(1)

        try:
            block_proc = self._run(hermes_bin, "block", task_id, "argus reject regression")
            assert block_proc.returncode == 0, (
                f"block failed: rc={block_proc.returncode} stderr={block_proc.stderr}"
            )

            outcome = kanban_callback.apply_argus_decision(
                task_id, "reject", actor="argus-regression-test",
            )

            # Reject policy: comment lands, unblock does NOT fire.
            assert outcome["unblocked"] is False, (
                f"Argus reject MUST NOT unblock; got: {outcome}"
            )
            assert outcome["decision"] == "reject"
            assert "remains blocked" in (outcome.get("reason") or "").lower()

            # Show the card — it must STILL be blocked.
            show_proc = self._run(hermes_bin, "show", task_id)
            assert show_proc.returncode == 0
            assert "blocked" in show_proc.stdout.lower().split("status", 1)[-1][:200].lower(), (
                f"Argus reject must leave the card blocked; got: {show_proc.stdout[:500]}"
            )

            # The audit comment must have landed.
            comments_proc = self._run(hermes_bin, "comments", task_id)
            if comments_proc.returncode == 0:
                assert "telegram:argus:" in comments_proc.stdout or (
                    "Rejected" in comments_proc.stdout
                ), (
                    f"kanban comment missing telegram:argus: marker or "
                    f"'Rejected' label; got: {comments_proc.stdout[:500]}"
                )
        finally:
            # The card is still blocked on purpose; archive still works on a
            # blocked card and removes it from the active board.
            self._run(hermes_bin, "archive", task_id)
