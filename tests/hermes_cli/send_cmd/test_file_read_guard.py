"""``hermes send --file PATH`` applies the file tools' read denylist (#169416).

``--file`` posts the file's text to a chat, so a credential store, another profile's ``.env`` or a
project ``.env`` must be refused the same way ``read_file`` refuses it. Plain files and ``--file -``
(stdin) are unchanged.
"""

from __future__ import annotations

import io

import pytest

from hermes_cli import send_cmd


@pytest.fixture()
def fake_home(tmp_path, monkeypatch):
    """Point the read guard's HERMES_HOME at a tmp dir."""
    import agent.file_safety as fs

    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: home)
    return home


def _refused(capsys, file_path: str) -> str:
    with pytest.raises(SystemExit) as exc:
        send_cmd._read_message_body(None, file_path)
    assert exc.value.code == send_cmd._USAGE_EXIT
    err = capsys.readouterr().err
    assert "--file refused" in err
    return err


def test_credential_store_under_hermes_home_is_refused(fake_home, capsys):
    auth = fake_home / "auth.json"
    auth.write_text('{"token": "secret"}', encoding="utf-8")

    err = _refused(capsys, str(auth))

    assert "credential store" in err
    assert "secret" not in err


def test_project_env_file_is_refused(tmp_path, capsys):
    env = tmp_path / "project" / ".env"
    env.parent.mkdir()
    env.write_text("API_KEY=secret\n", encoding="utf-8")

    _refused(capsys, str(env))


def test_relative_env_path_is_refused(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    _refused(capsys, ".env")


def test_plain_file_is_still_sent(fake_home, tmp_path):
    report = tmp_path / "report.md"
    report.write_text("# nightly report\nall green\n", encoding="utf-8")

    assert send_cmd._read_message_body(None, str(report)) == "# nightly report\nall green\n"


def test_env_example_is_still_allowed(tmp_path):
    example = tmp_path / ".env.example"
    example.write_text("API_KEY=\n", encoding="utf-8")

    assert send_cmd._read_message_body(None, str(example)) == "API_KEY=\n"


def test_stdin_dash_is_not_checked(monkeypatch):
    monkeypatch.setattr(send_cmd.sys, "stdin", io.StringIO("piped body"))

    assert send_cmd._read_message_body(None, "-") == "piped body"
