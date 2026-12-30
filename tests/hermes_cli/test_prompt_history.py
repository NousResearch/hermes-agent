"""Credential-bearing prompts never reach the on-disk CLI prompt history."""

from __future__ import annotations

import asyncio
import os
import stat
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from prompt_toolkit.buffer import Buffer

from cli import HermesCLI
from hermes_cli.prompt_history import CredentialSafeFileHistory

SECRET_PROMPT = "set the key to sk-abcdefghijklmnopqrstuvwxyz0123456789ABCD please"
URL_PROMPT = "fetch https://user:hunter2@example.com/report"


def test_credential_prompts_are_neither_persisted_nor_suggested(tmp_path):
    path = tmp_path / "history"
    history = CredentialSafeFileHistory(str(path))
    history.load()
    history.append_string("fix the bug in main.py")
    history.append_string(SECRET_PROMPT)
    history.append_string(URL_PROMPT)
    history.append_string("now run the tests")

    on_disk = path.read_text(encoding="utf-8")
    assert "fix the bug in main.py" in on_disk and "now run the tests" in on_disk
    assert "sk-abcdef" not in on_disk and "hunter2" not in on_disk
    # Auto-suggest reads these, so a secret is never painted beside the caret.
    assert SECRET_PROMPT not in history.get_strings() and URL_PROMPT not in history.get_strings()
    # A fresh process sees only the safe prompts.
    assert list(CredentialSafeFileHistory(str(path)).load_history_strings()) == [
        "now run the tests", "fix the bug in main.py",
    ]


@pytest.mark.parametrize("repeat_plain", [False, True])
def test_draft_cleared_by_double_escape_comes_back_with_up_but_never_reaches_disk(tmp_path, repeat_plain):
    """The check also matches harmless text, and a cleared draft has no other copy: Up must return
    every one of them, in order, for as long as this process runs."""
    path = tmp_path / "history"
    drafts = ["open https://example.org/docs?key=chapter1", "set DB_PASSWORD=" + "hunter2-not-real-9931"]
    if repeat_plain:
        drafts = ["run tests", drafts[0], "run tests"]
    cli = HermesCLI.__new__(HermesCLI)
    cli._attached_images = []

    async def clear_then_press_up():
        buf = Buffer(history=CredentialSafeFileHistory(str(path)), multiline=True)
        event = SimpleNamespace(app=SimpleNamespace(current_buffer=buf, invalidate=MagicMock()))

        async def painted():  # each repaint reloads the recall list
            buf.load_history_if_not_yet_loaded()
            await buf._load_history_task

        await painted()
        for draft in drafts:
            buf.insert_text(draft)
            cli._tui_handle_double_escape(event)
            assert buf.text == ""
            await painted()
        recalled = []
        for _ in drafts:
            buf.history_backward()
            recalled.append(buf.text)
        return recalled

    assert asyncio.run(clear_then_press_up()) == drafts[::-1]
    if repeat_plain:
        assert list(CredentialSafeFileHistory(str(path)).load_history_strings()) == ["run tests", "run tests"]
    else:
        assert not path.exists()


@pytest.mark.platforms("posix")  # file modes
def test_history_file_is_owner_only(tmp_path):
    path = tmp_path / "history"
    path.write_text("+older prompt\n", encoding="utf-8")
    path.chmod(0o644)  # what an older Hermes left behind under the umask default

    CredentialSafeFileHistory(str(path)).store_string("hello")

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert "hello" in path.read_text(encoding="utf-8")

    # A home its group shares (the NixOS module's 2770): the other members keep their access.
    path.chmod(0o660)
    os.chown(tmp_path, -1, os.getgid())  # macOS drops setgid on a folder of a group the user is not in
    tmp_path.chmod(0o2770)
    CredentialSafeFileHistory(str(path)).store_string("from another member")
    assert stat.S_IMODE(path.stat().st_mode) == 0o660

    # Setgid alone is not that: anyone on the machine can read files in a 2755 home.
    path.chmod(0o644)
    tmp_path.chmod(0o2755)
    CredentialSafeFileHistory(str(path)).store_string("in a home open to everyone")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
