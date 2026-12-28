"""A control code inside a secret, or inside the name in front of it, must not keep it from being hidden."""
import json
import time

import pytest

from agent import redact
from utils.text import strip_ansi

HEADER = "X-Api-Key: Q7wE9rT2yU5iO8pA3sD6fG1h"
TOKEN = "ghp_Q7wE9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm"
LINK = "\x1b]8;;http://x.y\x1b\\"
CODES = ["\x1b[31m", "\x1b[0m", "\x9b0m", LINK, "\x1b]0;title\x07", "\x1bPq\x1b\\", "\x1b(B", "\x07", "\u200b", "\u00ad",
         "\u2060", "\ufe0f"]
HIDERS = {
    "terminal": lambda text: redact.redact_terminal_output(text, "make"),
    "forced": lambda text: redact.redact_sensitive_text(text, force=True),
    "file": lambda text: redact.redact_sensitive_text(text, file_read=True),
    "code": redact.redact_code_output,
    "chat": redact.redact_for_egress,
}


def assert_hidden(shown: str) -> None:
    read = "".join(char for char in strip_ansi(shown) if char.isprintable())
    assert "yU5iO8pA3s" not in read and "8pA3sD6fG1" not in read, shown


@pytest.mark.parametrize("hider", HIDERS)
def test_a_code_anywhere_in_a_secret_or_its_name(hider):
    for secret in (HEADER, TOKEN):
        for code in CODES:
            for at in range(1, len(secret)):
                assert_hidden(HIDERS[hider](f"first line\n{secret[:at]}{code}{secret[at:]}\nlast line"))


def test_a_key_block_with_codes_behind_a_name():
    body = "yU5iO8pA3sD6fG1hyU5iO8pA3sD6fG1h\n" * 4
    for kind in ("RSA PRIVATE KEY", "PGP PRIVATE KEY BLOCK"):
        text = f"password: /ab${{V-----BE\u200eGIN {kind}-----\n\n{body[:40]}\x1b[0m{body[40:]}-----END {kind}-----\nend"
        assert_hidden(redact.redact_sensitive_text(text, force=True))


@pytest.mark.parametrize("typed_over", ["{0}q\b{1}", "{0}q\b \b{1}", "{0}q\x1b[1D{1}", "{0}q\x1b[{2}G{1}",
                                        "50% done\r{0}{1}"])
def test_a_secret_that_only_shows_after_overwriting(typed_over):
    for at in range(2, len(HEADER)):
        line = typed_over.format(HEADER[:at], HEADER[at:], at + 1)
        assert_hidden(redact.redact_sensitive_text(f"first line\n{line}\nlast line", force=True))


def test_background_output(monkeypatch, tmp_path):
    from terminal_backends import process_registry as registry

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for number, code in enumerate(["\x1b[31m", LINK, "\u200b", "q\x1b[1D"]):
        session = registry.ProcessSession(id=f"proc_{number}", command="make")
        with session._lock:
            session._append_locked(f"start\n{HEADER[:6]}{code}{HEADER[6:]}\n")
        monkeypatch.setattr(registry.process_registry, "_running", {session.id: session})
        assert_hidden(registry._redact_process_result(registry.process_registry.list_sessions()[0])["output_preview"])
        assert_hidden(registry._redact_process_result({"command": "make", **registry._completion_output(session)})["output"])
        session.exited, session.exit_code = True, 0
        registry.save_completed_result(session)
        saved = json.loads((tmp_path / "logs" / "process-results" / f"{session.id}.json").read_text())
        assert_hidden(saved["output"])


def test_text_without_a_secret_keeps_its_codes():
    text = f"\x1b[1mbuild\x1b[0m ok \u2764\ufe0f\r\n10%\r20%\r\n{LINK}docs\x1b]8;;\x1b\\ a\bb \x1b[2Kend\x1b]0;open"
    for hide in HIDERS.values():
        assert hide(text) == text
    link = "\x1b]8;;http://x.y\x1b\\<12+name@users.example.com>\x1b[0m wrote this"  # taken for a login URL before, too
    assert redact.redact_sensitive_text(link, force=True).endswith("@users.example.com>\x1b[0m wrote this")
    coloured = f"\x1b[32m{HEADER}\x1b[0m\n"  # found as before: only the value changes
    assert redact.redact_sensitive_text(coloured, force=True).startswith("\x1b[32mX-Api-Key: ")


def test_codes_built_to_be_slow_stay_cheap():
    for text in ("\x1b]" * 100_000, "\x1bP" * 100_000 + "\x07", "a" * 100_000 + "\r\x1b[1P" * 30_000):
        start = time.thread_time()
        redact.redact_sensitive_text(text, force=True)
        assert time.thread_time() - start < 5  # minutes if each one scanned or moved the rest of the line
