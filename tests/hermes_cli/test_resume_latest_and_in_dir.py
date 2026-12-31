"""Tests for `--resume latest` and `--in DIR` launch sugar.

`hermes --tui --resume latest --in ./dir` (and the classic-CLI equivalents)
resolve "latest" through the same workspace-scoped MRU lookup as `-c`, with
`--in` re-homing the process before any session resolution happens.
"""

from __future__ import annotations

from argparse import Namespace

import pytest


def _args(**overrides):
    base = {
        "cli": False,
        "continue_last": None,
        "in_dir": None,
        "model": None,
        "no_restore_cwd": False,
        "provider": None,
        "query": None,
        "resume": None,
        "safe_mode": False,
        "toolsets": None,
        "tui": True,
        "tui_dev": False,
        "worktree": False,
    }
    base.update(overrides)
    return Namespace(**base)


@pytest.fixture
def main_mod(monkeypatch):
    import hermes_cli.main as mod

    monkeypatch.setattr(mod, "_has_any_provider_configured", lambda: True)
    monkeypatch.setattr(mod, "_sync_bundled_skills_for_startup", lambda: False)
    monkeypatch.setattr(mod, "_pin_kanban_board_env", lambda: None)
    return mod


@pytest.fixture
def launched(main_mod, monkeypatch):
    """Capture the _launch_tui call instead of exec'ing Node."""
    captured = {}

    def fake_launch(resume_session_id=None, **kwargs):
        captured["resume"] = resume_session_id
        captured.update(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(main_mod, "_launch_tui", fake_launch)
    monkeypatch.setattr("hermes_cli.session_worktree.move_before_tui", lambda args: None, raising=False)  # needs a gateway
    return captured


# ---------------------------------------------------------------------------
# argparse surface
# ---------------------------------------------------------------------------


def test_top_level_parser_accepts_in_and_resume_latest():
    from hermes_cli._parser import build_top_level_parser

    parser, _subparsers, _chat = build_top_level_parser()
    args = parser.parse_args(["--tui", "--resume", "latest", "--in", "./dir"])
    assert args.tui is True
    assert args.resume == "latest"
    assert args.in_dir == "./dir"


def test_chat_subparser_accepts_in_flag():
    from hermes_cli._parser import build_top_level_parser

    parser, _subparsers, _chat = build_top_level_parser()
    args = parser.parse_args(["chat", "--in", "/tmp", "--resume", "latest"])
    assert args.in_dir == "/tmp"
    assert args.resume == "latest"


def test_top_level_in_value_not_mistaken_for_subcommand(monkeypatch):
    # `hermes --in chat` — "chat" is the flag's value, not the subcommand.
    import sys

    import hermes_cli.main as mod

    monkeypatch.setattr(sys, "argv", ["hermes", "--in", "chat", "--resume", "latest"])
    assert mod._first_positional_argv() is None


# ---------------------------------------------------------------------------
# --resume latest resolution
# ---------------------------------------------------------------------------


def test_resume_latest_resolves_to_mru_session(main_mod, launched, monkeypatch):
    monkeypatch.setattr(
        main_mod, "_resolve_last_session", lambda source="cli": "20260807_120000_abc123"
    )
    # Keyword must NOT fall through to title resolution.
    monkeypatch.setattr(
        main_mod,
        "_resolve_session_by_name_or_id",
        lambda val: val if val != "latest" else pytest.fail("'latest' hit title resolution"),
    )

    with pytest.raises(SystemExit) as exc:
        main_mod.cmd_chat(_args(resume="latest"))
    assert exc.value.code == 0
    assert launched["resume"] == "20260807_120000_abc123"


def test_resume_latest_tui_falls_back_to_cli_source(main_mod, launched, monkeypatch):
    calls = []

    def fake_resolve(source="cli"):
        calls.append(source)
        return "cli_session_1" if source == "cli" else None

    monkeypatch.setattr(main_mod, "_resolve_last_session", fake_resolve)
    monkeypatch.setattr(main_mod, "_resolve_session_by_name_or_id", lambda v: v)

    with pytest.raises(SystemExit) as exc:
        main_mod.cmd_chat(_args(resume="latest"))
    assert exc.value.code == 0
    assert calls == ["tui", "cli"]
    assert launched["resume"] == "cli_session_1"


def test_resume_latest_is_case_insensitive(main_mod, launched, monkeypatch):
    monkeypatch.setattr(main_mod, "_resolve_last_session", lambda source="cli": "sess_1")
    monkeypatch.setattr(main_mod, "_resolve_session_by_name_or_id", lambda v: v)

    with pytest.raises(SystemExit):
        main_mod.cmd_chat(_args(resume="Latest"))
    assert launched["resume"] == "sess_1"


def test_resume_latest_no_sessions_exits_with_error(main_mod, monkeypatch, capsys):
    monkeypatch.setattr(main_mod, "_resolve_last_session", lambda source="cli": None)

    with pytest.raises(SystemExit) as exc:
        main_mod.cmd_chat(_args(resume="latest"))
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "No previous TUI session found" in out


def test_resume_real_id_untouched_by_latest_keyword(main_mod, launched, monkeypatch):
    monkeypatch.setattr(
        main_mod,
        "_resolve_last_session",
        lambda source="cli": pytest.fail("MRU lookup must not run for explicit IDs"),
    )
    monkeypatch.setattr(main_mod, "_resolve_session_by_name_or_id", lambda v: v)

    with pytest.raises(SystemExit):
        main_mod.cmd_chat(_args(resume="20260807_120000_abc123"))
    assert launched["resume"] == "20260807_120000_abc123"


# ---------------------------------------------------------------------------
# --in DIR
# ---------------------------------------------------------------------------


def test_in_dir_chdirs_before_session_resolution(main_mod, launched, monkeypatch, tmp_path):
    import os

    target = tmp_path / "projdir"
    target.mkdir()
    start = os.getcwd()
    seen_cwd = {}

    def fake_resolve(source="cli"):
        seen_cwd["at_resolve"] = os.getcwd()
        return "sess_scoped"

    monkeypatch.setattr(main_mod, "_resolve_last_session", fake_resolve)
    monkeypatch.setattr(main_mod, "_resolve_session_by_name_or_id", lambda v: v)

    try:
        with pytest.raises(SystemExit):
            main_mod.cmd_chat(_args(resume="latest", in_dir=str(target)))
    finally:
        os.chdir(start)

    assert seen_cwd["at_resolve"] == str(target.resolve())
    assert launched["resume"] == "sess_scoped"


def test_in_dir_sets_no_restore_cwd(main_mod, launched, monkeypatch, tmp_path):
    import os

    target = tmp_path / "pin-here"
    target.mkdir()
    start = os.getcwd()

    args = _args(resume=None, in_dir=str(target))
    try:
        with pytest.raises(SystemExit):
            main_mod.cmd_chat(args)
    finally:
        os.chdir(start)

    assert args.no_restore_cwd is True


def test_in_dir_missing_directory_exits(main_mod, monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main_mod.cmd_chat(_args(in_dir=str(tmp_path / "nope")))
    assert exc.value.code == 1
    assert "--in directory not found" in capsys.readouterr().out


@pytest.mark.platforms("linux")
def test_in_dir_expands_user_home(main_mod, launched, monkeypatch, tmp_path):
    import os

    home = tmp_path / "home"
    (home / "proj").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    start = os.getcwd()

    try:
        with pytest.raises(SystemExit):
            main_mod.cmd_chat(_args(in_dir="~/proj"))
        assert os.getcwd() == str((home / "proj").resolve())
    finally:
        os.chdir(start)


# ---------------------------------------------------------------------------
# --in must win over an inherited TERMINAL_CWD (#106220)
# ---------------------------------------------------------------------------


def test_in_dir_replaces_inherited_terminal_cwd(main_mod, monkeypatch, tmp_path):
    """A parent Hermes surface, the shell or .env can export TERMINAL_CWD before
    the CLI starts. Every cwd consumer prefers that variable over the process
    cwd, so a bare chdir left the Codex app-server thread, the terminal tool and
    context-file discovery in the inherited directory."""
    import os
    from pathlib import Path

    from agent.runtime_cwd import resolve_agent_cwd

    inherited = tmp_path / "inherited"
    target = tmp_path / "target"
    inherited.mkdir()
    target.mkdir()
    monkeypatch.chdir(inherited)
    monkeypatch.setenv("TERMINAL_CWD", str(inherited))

    args = _args(in_dir=str(target))
    main_mod._apply_in_dir(args)

    assert Path.cwd().resolve() == target.resolve()
    assert Path(os.environ["TERMINAL_CWD"]).resolve() == target.resolve()
    assert resolve_agent_cwd().resolve() == target.resolve()
    assert args.no_restore_cwd is True


def test_in_dir_leaves_unset_terminal_cwd_unset(main_mod, monkeypatch, tmp_path):
    """Without an inherited value the backends already derive from the process
    cwd (local exports os.getcwd() at cli import, docker mounts it, the TUI
    child inherits the chdir). Pre-seeding a host path here would leak it into
    ssh/container backends that must keep their own default."""
    import os

    target = tmp_path / "target"
    target.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)

    main_mod._apply_in_dir(_args(in_dir=str(target)))

    assert "TERMINAL_CWD" not in os.environ


# ---------------------------------------------------------------------------
# --in moves a resumed session (its tools run in the gateway, not in this process)
# ---------------------------------------------------------------------------


def _snapshot(cwd, revision=3):
    return {"session_id": "s", "stored_session_id": "s", "messages": [], "revision": revision,
            "execution_generation": 2, "info": {"cwd": cwd}}


def _refuse(method, params, reason):
    from hermes_cli.gateway_client import GatewayClientError
    if method == "session.mutate" and reason:
        raise GatewayClientError(reason)


@pytest.mark.parametrize("client", ["classic", "one-shot"])
def test_in_dir_moves_the_resumed_session_and_a_busy_one_says_so(client, tmp_path):
    """The classic CLI ignored ``--in`` (commands kept running in the old folder) and ``-z`` refused it."""
    import asyncio
    import types
    from hermes_cli.gateway_client import GatewayClientError
    from hermes_cli.gateway_session_store import GatewaySessionStore
    old, new = tmp_path / "old", tmp_path / "new"
    new.mkdir()  # ``old`` is gone: the move must not need it

    def resume(in_dir, reason=None):
        calls, cwd = [], [str(old)]

        def answer(method, **params):
            _refuse(method, params, reason)
            calls.append((method, params))
            if method == "session.mutate":
                cwd[0] = params["payload"]["cwd"]
            return _snapshot(cwd[0])
        if client == "one-shot":
            from hermes_cli.gateway_chat import move_resumed

            async def rpc(method, **params):
                return answer(method, **params)
            snapshot = asyncio.run(move_resumed(types.SimpleNamespace(rpc=rpc), _args(resume="s", in_dir=in_dir),
                                                _snapshot(str(old))))
        else:
            connection = types.SimpleNamespace(
                call=answer, final=False, resume=lambda call, sid, typed=False: call("session.resume", session_id=sid),
                state=lambda sid: types.SimpleNamespace(adopt_snapshot=lambda snap: None))
            store = GatewaySessionStore(connection)
            store.open_session(types.SimpleNamespace(session_id="s", _resumed=True, _resume_in_dir=in_dir))
            snapshot = store.current
        return snapshot["info"]["cwd"], [p for m, p in calls if m == "session.mutate"]

    cwd, moves = resume(str(new))
    assert cwd == str(new)
    assert [(m["operation"], m["expected_revision"], m["expected_generation"]) for m in moves] == [("workspace", 3, 2)]
    assert resume(None) == (str(old), [])  # no --in: the session keeps its own folder
    with pytest.raises(GatewayClientError, match="still working.*not moved.*nothing was sent"):
        resume(str(new), reason="session_busy")
    # The chat's own folder is sent too (an earlier ``cd`` may have left it); a busy chat there just queues.
    assert [m["payload"] for m in resume(str(old))[1]] == [{"cwd": str(old)}]
    assert resume(str(old), reason="session_busy") == (str(old), [])


def test_in_dir_with_create_if_missing_leaves_an_existing_session_alone(tmp_path):
    """Every bot-to-bot DM is ``--in ~ -c "Bot Chat" --create-if-missing``: it must not re-home the chat."""
    from hermes_cli.gateway_chat import resume_target
    assert resume_target(_args(in_dir=str(tmp_path), continue_last="Bot Chat", create_if_missing=True)) is None
    assert resume_target(_args(in_dir=str(tmp_path), continue_last="Bot Chat")) == str(tmp_path.resolve())


def test_tui_resume_refuses_a_changed_flag_before_it_moves_the_session(monkeypatch, tmp_path):
    import asyncio
    import contextlib
    import types
    from hermes_cli import gateway_chat
    from hermes_cli.gateway_client import GatewayClientError
    calls = []

    async def rpc(method, **params):
        calls.append(method)
        return _snapshot("/old")

    @contextlib.asynccontextmanager
    async def connect():
        yield types.SimpleNamespace(rpc=rpc)
    monkeypatch.setattr(gateway_chat, "connect_gateway", connect)
    with pytest.raises(GatewayClientError, match="--max-turns differs"):
        asyncio.run(gateway_chat.move_attached(_args(resume="s", in_dir=str(tmp_path), max_turns=1)))
    assert "session.mutate" not in calls
