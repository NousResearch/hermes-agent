"""``--resume`` and ``/resume`` accept a pull request: a full URL or ``owner/repo#N`` reaches the chat
that worked on it, read from this profile's own message search (no network, no checkout); a bare
number two repositories share lists both instead of guessing."""

import json
from argparse import Namespace

import pytest

WIDGETS = "https://github.com/acme/widgets/pull/42"
GADGETS = "https://github.com/acme/gadgets/pull/42"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Two archived chats that each ran ``gh pr create`` and got PR 42, in different repositories."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home)) as store:
        for i, (sid, url) in enumerate((("widgets_chat", WIDGETS), ("gadgets_chat", GADGETS))):
            seed_session(store, sid, "cli", title=f"{sid} title", archived=True, end_reason="user_exit")
            seed_messages(store, sid, {"role": "user", "content": "open a PR", "timestamp": 100.0 + i},
                          {"role": "tool", "tool_call_id": "c1", "timestamp": 101.0 + i,
                           "content": json.dumps({"output": url + "\n", "exit_code": 0})})
    return home


def _resolve(value):
    from hermes_cli.main import _resolve_chat_session_args

    args = Namespace(resume=value, continue_last=None, in_dir=None, no_restore_cwd=True, worktree=False,
                     create_if_missing=False)
    _resolve_chat_session_args(args, use_tui=False)
    return args.resume


def test_pull_request_url_resumes_that_repositorys_chat_and_a_shared_number_lists_both(home, capsys):
    assert _resolve(WIDGETS) == "widgets_chat"
    assert _resolve(GADGETS + "/files") == "gadgets_chat"
    assert _resolve("acme/gadgets#42") == "gadgets_chat"
    assert _resolve("widgets_chat title") == "widgets_chat"  # a title still wins over PR parsing

    with pytest.raises(SystemExit) as exc:
        _resolve("42")  # not a TTY under pytest: no picker, so list and exit
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert WIDGETS in err and GADGETS in err

    with pytest.raises(SystemExit):
        _resolve("https://github.com/acme/widgets/pull/43")
    assert "pull/43" in capsys.readouterr().err
    assert _resolve("99") == "99"  # a bare number naming no PR keeps the plain "Session not found" path


def test_slash_resume_reaches_the_pull_request_chat_and_lists_an_ambiguous_number(home, capsys):
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    from hermes_cli.gateway_session_store import SurfaceLabelReader
    from persistence_assembly import open_persistence_reader

    with open_persistence_reader(home) as store:
        cli = CLICommandsMixin.__new__(CLICommandsMixin)
        cli._session_db = SurfaceLabelReader(store)
        target_id, meta = cli._resolve_resume_target(GADGETS)
        assert target_id == "gadgets_chat" and meta["title"] == "gadgets_chat title"

        assert cli._resolve_resume_target("#42") is None
        out = capsys.readouterr().out
        assert WIDGETS in out and GADGETS in out
