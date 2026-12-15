import pytest

from hermes_cli.secret_prompt import _collect_masked_input, _posix_key_reader, masked_secret_prompt


def _run_collect(chars: str):
    output: list[str] = []
    iterator = iter(chars)

    def read_char() -> str:
        return next(iterator, "")

    def write(text: str) -> None:
        output.append(text)

    value = _collect_masked_input(
        read_char,
        write,
        "API key: ",
    )
    return value, "".join(output)


def test_collect_masked_input_shows_feedback_without_echoing_secret():
    value, output = _run_collect("secret\n")

    assert value == "secret"
    assert output == "API key: ******\r\n"
    assert "secret" not in output




def test_collect_masked_input_raises_keyboard_interrupt():
    output: list[str] = []

    with pytest.raises(KeyboardInterrupt):
        _collect_masked_input(
            lambda: "\x03",
            output.append,
            "API key: ",
        )

    assert "".join(output) == "API key: \r\n"


def test_masked_secret_prompt_falls_back_to_getpass_for_non_tty(monkeypatch):
    class NonTty:
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", NonTty())
    monkeypatch.setattr("sys.stdout", NonTty())
    monkeypatch.setattr("getpass.getpass", lambda prompt: f"value from {prompt}")

    assert masked_secret_prompt("API key: ") == "value from API key: "


@pytest.mark.platforms("posix")  # a raw pty is the terminal the POSIX prompt reads
def test_masked_prompt_on_a_terminal_keeps_key_sequences_out_of_the_secret(monkeypatch):
    """Arrow, Home and Delete keys pressed mid-secret are not typed into it (#64134)."""
    import os
    import tty

    master, slave = os.openpty()
    # The masked echo goes to a second terminal: a restore with TCSADRAIN waits for the input
    # terminal's unread output to drain, which never happens on macOS when nothing reads it.
    out_master, out_slave = os.openpty()
    real_setraw = tty.setraw

    def setraw_then_type(fd, *args):
        real_setraw(fd, *args)  # flushes pending input, so keys go in once the prompt is raw
        # Up arrow (CSI), Home (SS3), Delete (CSI with a parameter), Linux-console F1, a lone Escape.
        os.write(master, b"ab\x1b[Acd\x1bOHef\x1b[3~g\x1b[[A\x1bh\r")

    monkeypatch.setattr(tty, "setraw", setraw_then_type)
    # newline="\n" as POSIX sys.stdin has it: the default would hold a final "\r" back.
    term_in = os.fdopen(slave, "r", closefd=False, newline="\n", encoding="utf-8")  # windows-footgun: ok (a pty, posix-only)
    with term_in, os.fdopen(out_slave, "w", closefd=False, encoding="utf-8") as term_out:
        monkeypatch.setattr("sys.stdin", term_in)
        monkeypatch.setattr("sys.stdout", term_out)
        try:
            assert masked_secret_prompt("API key: ") == "abcdefgh"
        finally:
            for fd in (master, slave, out_master, out_slave):
                os.close(fd)


@pytest.mark.parametrize(("keys", "outcome"), [
    ("ab\x1b[\x03", KeyboardInterrupt), ("ab\x1b[1;\x03", KeyboardInterrupt), ("ab\x1bO\x03", KeyboardInterrupt),
    ("ab\x1b[", EOFError), ("ab\x1b[1\r", "ab"), ("ab\x1b[\rzz", "ab"),
])
def test_a_truncated_key_sequence_never_swallows_ctrl_c_enter_or_eof(keys, outcome):
    """A control key after an incomplete escape sequence still cancels, submits or ends the prompt."""
    chars = iter(keys)
    read_key = _posix_key_reader(lambda: next(chars, ""))
    if isinstance(outcome, str):
        assert _collect_masked_input(read_key, lambda _t: None, "API key: ") == outcome
    else:
        with pytest.raises(outcome):
            _collect_masked_input(read_key, lambda _t: None, "API key: ")
