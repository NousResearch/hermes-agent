"""``hermes -r <session> <message>``: the words after a session's name are the first message.

Real parser and argv join against a real session store in the sandboxed HERMES_HOME."""

import pytest

from hermes_cli._parser import build_top_level_parser
from hermes_cli.main import _coalesce_session_name_args
from hermes_cli.main_resume_args import apply_resume_message
from hermes_state import SessionDB

SID = "20261007_191147_38b910"
TITLE = ["Pokemon", "Agent", "Dev"]


@pytest.fixture
def sessions():
    db = SessionDB()
    db.create_session(SID, source="cli")
    db.create_session("20261007_191200_aaaaaa", source="cli")
    db.set_session_title("20261007_191200_aaaaaa", " ".join(TITLE))
    db.close()


def _launch(argv):
    args = build_top_level_parser()[0].parse_args(_coalesce_session_name_args(argv))
    apply_resume_message(args)
    return args.resume or args.continue_last, getattr(args, "query", None)


@pytest.mark.parametrize("argv, expected", [
    (["-r", SID, "what", "changed?"], (SID, "what changed?")),
    (["-c", *TITLE, "add", "tests"], (" ".join(TITLE), "add tests")),
    (["-r", "latest", "go", "on"], ("latest", "go on")),
    (["-r", "@claude", "update", "the", "tests"], ("@claude", "update the tests")),
    # Command names are ordinary words in a message, with and without ``chat``.
    (["chat", "-r", SID, "update", "the", "tests"], (SID, "update the tests")),
    (["-r", SID, "update", "the", "tests"], (SID, "update the tests")),
    (["-r", SID, "chat", "about", "the", "model"], (SID, "chat about the model")),
])
def test_words_after_a_session_are_the_first_message(sessions, argv, expected):
    assert _launch(argv) == expected


@pytest.mark.parametrize("argv, expected", [
    (["-c", *TITLE], (" ".join(TITLE), None)),
    (["-r", SID, "chat", "-q", "hi"], (SID, "hi")),
    (["-r", "20991231_000000_ffffff", "hello", "there"], ("20991231_000000_ffffff hello there", None)),
    # One quoted argument is a name, never split into another session plus a message.
    (["-c", " ".join([*TITLE, "2"])], (" ".join([*TITLE, "2"]), None)),
])
def test_a_session_name_is_not_mistaken_for_a_message(sessions, argv, expected):
    assert _launch(argv) == expected


def test_startup_does_not_read_a_message_as_a_command():
    """The gateway's startup watchdog hard-exits after 300s, so a chat must never arm it."""
    from hermes_cli._parser import command_argv
    from hermes_cli.main import _argv_is_gateway_run
    message = ["-r", SID, "gateway", "run", "fails"]
    assert command_argv(message) == [] and not _argv_is_gateway_run(message)
    assert not _argv_is_gateway_run(["chat", *message])
    launch = ["-p", "work", "gateway", "run"]
    assert command_argv(launch) == ["gateway", "run"] and _argv_is_gateway_run(launch)
