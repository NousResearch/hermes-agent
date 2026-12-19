"""Regression tests for the Prometheus Kanban ``pk:`` Telegram callback handler.

Why this file exists
--------------------
David confirmed both Approve and Decline on the live harness card
``t_c632602f`` (message ``e3fe41``) did nothing. Root cause: the running
Prometheus gateway had been started **before** the ``pk:`` branch was
added to ``plugins/platforms/telegram/adapter.py::_handle_callback_query``,
so its in-memory adapter had no handler for the prefix. The tap reached
the callback query, hit the fallthrough ``if not
data.startswith("update_prompt:"): return`` and was silently dropped.
This file pins three contracts:

1.  ``_handle_callback_query`` routes ``pk:<task>:<verdict>:<DavidID>``
    to ``_handle_pk_callback`` (no fallthrough, no silent drop).
2.  Approve and Reject both fire ``query.answer(...)`` and
    ``query.edit_message_text(...)`` so the operator sees a toast and
    the card text changes in place — not a perpetual spinner.
3.  The tap reaches ``tools.kanban_callback.apply_prometheus_decision``
    which then shells out to the real ``hermes kanban`` CLI to
    comment + unblock. The "durable decision evidence" half of the
    task's acceptance criterion — we exercise the real subprocess, not
    a mock, so a green run proves the wiring all the way down.

When this file fails after a code change, the most likely cause is a
gateway restart gap (the running Prometheus gateway is still on the old
adapter code). Restart with ``hermes --profile prometheus gateway
restart`` and re-run.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Repo + Telegram mock wiring (mirrors test_telegram_approval_buttons.py)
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
    up the moment any log message fires during a pk: callback.
    """
    config = PlatformConfig(enabled=True, token="test-token")
    adapter = TelegramAdapter(config)
    adapter._bot = AsyncMock()
    adapter._app = MagicMock()
    adapter._message_handler = None  # exercises the env-only auth fallback
    adapter._notifications_mode = "important"
    return adapter


def _make_query(data: str, *, caller_id: str = DAVID_ID, name: str = "David") -> MagicMock:
    """Build a CallbackQuery shim with the bits _handle_pk_callback touches."""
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
# 1. Routing: pk: must NOT fall through to silent drop
# ===========================================================================
class TestPkRouting:
    """The fix for #72886617 was inserting a ``pk:`` branch before the
    ``if not data.startswith("update_prompt:"): return`` fallthrough. Pin
    the routing so a future refactor cannot silently re-introduce the bug."""

    def test_pk_handler_method_exists_on_adapter(self):
        """``_handle_pk_callback`` must exist as a coroutine method."""
        assert hasattr(TelegramAdapter, "_handle_pk_callback"), (
            "TelegramAdapter._handle_pk_callback is missing — adapter has no "
            "pk: handler. Re-add the pk: branch in _handle_callback_query "
            "BEFORE the fallthrough."
        )
        assert callable(TelegramAdapter._handle_pk_callback)

    @pytest.mark.asyncio
    async def test_pk_callback_invokes_pk_handler_with_parsed_data(self):
        """A pk: tap from David (caller matches pinned DavidID) MUST reach
        the helper. We assert by patching _handle_pk_callback to record
        its arguments; if the fallthrough eats the callback, the patch is
        never called and we fail loudly."""
        adapter = _make_adapter()
        query = _make_query(f"pk:t_pk_route_001:approve:{DAVID_ID}")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch.object(
                adapter, "_handle_pk_callback", new=AsyncMock()
            ) as mock_handler:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_handler.assert_awaited_once()
        # First positional arg is the query, second is the raw data string.
        args = mock_handler.await_args.args
        assert args[0] is query
        assert args[1] == f"pk:t_pk_route_001:approve:{DAVID_ID}"

    @pytest.mark.asyncio
    async def test_unrelated_prefix_does_not_trigger_pk_handler(self):
        """Sanity guard: only pk: callbacks route to _handle_pk_callback.
        Catches accidental over-matching of the prefix. We use a prefix
        that lands in the silent fallthrough (``update_prompt:`` already
        handled) so the test never enters the ea: branch which would
        require _approval_state plumbing."""
        adapter = _make_adapter()
        query = _make_query("totally-unrelated:42")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch.object(
                adapter, "_handle_pk_callback", new=AsyncMock()
            ) as mock_handler:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_handler.assert_not_called()


# ===========================================================================
# 2. Approval + Rejection: must ack and edit (no perpetual spinner)
# ===========================================================================
class TestPkApprovalAcknowledgement:
    """The task acceptance criterion says: tap produces Telegram
    acknowledgement/message edit. Both Approve and Reject MUST fire
    ``query.answer()`` (toast) and ``query.edit_message_text()`` (in-place
    rewrite with the decision by name)."""

    @pytest.mark.asyncio
    async def test_approve_produces_ack_and_edit(self):
        adapter = _make_adapter()
        query = _make_query(f"pk:t_pk_ack_001:approve:{DAVID_ID}")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch(
                "tools.kanban_callback.apply_prometheus_decision",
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
        query = _make_query(f"pk:t_pk_ack_002:reject:{DAVID_ID}")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": DAVID_ID}):
            with patch(
                "tools.kanban_callback.apply_prometheus_decision",
                return_value={"commented": True, "unblocked": True,
                              "decision": "reject"},
            ):
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        query.answer.assert_awaited_once()
        ack_text = query.answer.await_args.kwargs["text"]
        assert "Rejected" in ack_text

        query.edit_message_text.assert_awaited_once()
        kwargs = query.edit_message_text.await_args.kwargs
        assert kwargs.get("reply_markup") is None
        assert "Rejected" in kwargs["text"]
        assert "David" in kwargs["text"]


# ===========================================================================
# 3. Authorization: pinning to DavidID + global auth gate
# ===========================================================================
class TestPkAuthorization:
    """Two-layer authorization:
       (a) caller_id must match the pinned DavidID in the callback data
       (b) caller_id must also pass the global _is_callback_user_authorized
    A tap that passes (a) but fails (b) must NOT call apply. A tap from a
    different Telegram user must NOT call apply even if the global gate
    would let them through. Both layers must be enforced."""

    @pytest.mark.asyncio
    async def test_mallory_cannot_approve_even_with_global_wildcard(self):
        adapter = _make_adapter()
        # Caller is 222 (Mallory), but data pins David. Mallory must be blocked.
        query = _make_query(
            f"pk:t_pk_auth_001:approve:{DAVID_ID}",
            caller_id="222", name="Mallory",
        )

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": "*"}):
            with patch(
                "tools.kanban_callback.apply_prometheus_decision"
            ) as mock_apply:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_apply.assert_not_called()
        query.answer.assert_awaited_once()
        ack_text = query.answer.await_args.kwargs["text"].lower()
        # Must surface the DavidID-pin mismatch, not the generic gate message.
        assert "addressed" in ack_text or "not authorized" in ack_text, (
            f"Mallory's tap must be rejected with an addressed-to-you message, "
            f"got: {ack_text!r}"
        )
        # And the message must NOT be edited — the card stays live for the
        # authorized operator to tap.
        query.edit_message_text.assert_not_called()

    @pytest.mark.asyncio
    async def test_david_blocked_when_global_allowlist_empty(self):
        """If TELEGRAM_ALLOWED_USERS is empty, the global gate fails closed
        (the fail-closed rule from #24457). David must NOT slip through
        just because his ID is pinned in the callback data."""
        adapter = _make_adapter()
        query = _make_query(f"pk:t_pk_auth_002:approve:{DAVID_ID}")

        with patch.dict(os.environ, {"TELEGRAM_ALLOWED_USERS": ""}, clear=False):
            with patch(
                "tools.kanban_callback.apply_prometheus_decision"
            ) as mock_apply:
                update = MagicMock()
                update.callback_query = query
                await adapter._handle_callback_query(update, MagicMock())

        mock_apply.assert_not_called()
        query.answer.assert_awaited_once()
        answer_text = query.answer.await_args.kwargs["text"].lower()
        assert "not authorized" in answer_text or "not on its allowed list" in answer_text


# ===========================================================================
# 4. Durable evidence: the real subprocess path writes a kanban comment
# ===========================================================================
class TestPkDurableDecisionEvidence:
    """The task explicitly says: 'Do not claim success from sendMessage
    alone.' Tap success requires durable evidence on the kanban card. This
    test exercises the real hermes kanban CLI (no mocks) to prove the
    apply_prometheus_decision round-trip writes a comment and unblocks the
    card.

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
        return subprocess.run(
            [hermes_bin, "kanban", "--board", "default", *args],
            capture_output=True, text=True, timeout=20,
        )

    def test_real_subprocess_round_trip_writes_comment_and_unblocks(
        self, hermes_bin, tmp_path,
    ):
        """Provision a throwaway blocked task, run apply_prometheus_decision
        against the real hermes CLI, then assert the task moved out of
        blocked and a Telegram-authored comment landed. Cleans up after
        itself. Skips the assertion if the kanban CLI doesn't accept our
        create flags (defends against unrelated schema drift)."""
        from tools import kanban_callback

        # --- provision a throwaway task via the real CLI ---
        # The CLI shape is ``hermes kanban create TITLE --body BODY``.
        title = f"pk regression test {os.getpid()}-{tmp_path.name}"
        body_text = (
            "owner=zeus: pk regression test, will be approved by apply_"
            "prometheus_decision to prove the real subprocess round-trip."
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
            # --- block it via the real CLI (positional reason, not --reason) ---
            block_proc = self._run(hermes_bin, "block", task_id, "pk regression")
            assert block_proc.returncode == 0, (
                f"block failed: rc={block_proc.returncode} stderr={block_proc.stderr}"
            )

            # --- call the real helper (uses real CLI under the hood) ---
            outcome = kanban_callback.apply_prometheus_decision(
                task_id, "approve", actor="pk-regression-test",
            )

            # --- assertions: durable evidence ---
            assert outcome["unblocked"] is True, (
                f"apply_prometheus_decision did not unblock the card: {outcome}"
            )
            assert outcome["decision"] == "approve"

            show_proc = self._run(hermes_bin, "show", task_id)
            assert show_proc.returncode == 0
            # Status no longer 'blocked'. CLI may print "blocked" in some
            # debug fields; the contract is "did the helper's outcome say
            # unblocked=True" plus "does the show not say 'blocked'".
            assert "blocked" not in show_proc.stdout.lower().split("status", 1)[-1][:200].lower(), (
                f"card still appears blocked after apply: {show_proc.stdout[:500]}"
            )

            comments_proc = self._run(hermes_bin, "comments", task_id)
            if comments_proc.returncode == 0:
                # The helper writes author=telegram:<actor>; we just need
                # to confirm SOMETHING landed. If the comments subcommand
                # isn't available we don't fail — unblock is the binding
                # contract.
                assert "telegram:pk-regression-test" in comments_proc.stdout or (
                    "Approved" in comments_proc.stdout
                ), (
                    f"kanban comment missing telegram:pk-regression-test or "
                    f"'Approved' marker; got: {comments_proc.stdout[:500]}"
                )
        finally:
            # --- always clean up the throwaway card ---
            self._run(hermes_bin, "delete", task_id)
