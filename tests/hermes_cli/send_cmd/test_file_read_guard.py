"""``hermes send --file PATH`` applies the file tools' read denylist (#169416).

``--file`` posts the file's text to a chat, so a credential store, another profile's ``.env`` or a
project ``.env`` must be refused the same way ``read_file`` refuses it. Plain files and ``--file -``
(stdin) are unchanged.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys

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


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("name", [".env", ".env.production", ".envrc"])
def test_env_link_to_a_file_with_another_name_is_refused(tmp_path, capsys, name):
    """A project's ``.env`` is often a link to one shared secrets file."""
    shared = tmp_path / "shared" / "prod-secrets"
    shared.parent.mkdir()
    shared.write_text("API_KEY=secret\n", encoding="utf-8")
    link = tmp_path / name
    link.symlink_to(shared)

    assert "environment file" in _refused(capsys, str(link))


@pytest.mark.platforms("posix")
def test_link_with_another_name_to_an_env_file_is_refused(tmp_path, capsys):
    (tmp_path / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    link = tmp_path / "report.md"
    link.symlink_to(tmp_path / ".env")

    assert "environment file" in _refused(capsys, str(link))


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("hops", [1, 3])
def test_env_link_in_the_middle_of_a_chain_is_refused(tmp_path, capsys, hops):
    """``report.md -> … -> project/.env -> ../shared/prod-secrets``, with relative links."""
    for folder in ("shared", "project", "docs"):
        (tmp_path / folder).mkdir()
    (tmp_path / "shared" / "prod-secrets").write_text("API_KEY=secret\n", encoding="utf-8")
    (tmp_path / "project" / ".env").symlink_to("../shared/prod-secrets")
    target = "../project/.env"
    for hop in range(hops):
        (tmp_path / "docs" / f"report{hop}.md").symlink_to(target)
        target = f"report{hop}.md"

    assert "environment file" in _refused(capsys, str(tmp_path / "docs" / target))


@pytest.mark.platforms("posix")
def test_chain_of_links_to_a_plain_file_is_still_sent(tmp_path):
    (tmp_path / "2026-12-31.md").write_text("all green", encoding="utf-8")
    (tmp_path / "latest.md").symlink_to("2026-12-31.md")
    (tmp_path / "report.md").symlink_to("latest.md")

    assert send_cmd._read_message_body(None, str(tmp_path / "report.md")) == "all green"


@pytest.mark.platforms("posix")
def test_link_loop_is_a_usage_error(tmp_path, capsys):
    loop = tmp_path / "loop.md"
    loop.symlink_to(loop)

    with pytest.raises(SystemExit) as exc:
        send_cmd._read_message_body(None, str(loop))
    assert exc.value.code == send_cmd._USAGE_EXIT
    assert "cannot read" in capsys.readouterr().err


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


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("name", ["/dev/stdin", "/dev/fd/0", "/dev/./stdin"])
def test_stdin_by_device_name_is_still_read(name):
    """``cmd | hermes send --file /dev/stdin`` in a script keeps working."""
    done = subprocess.run(
        [sys.executable, "-c", "import sys; from hermes_cli import send_cmd; "
                               "print(send_cmd._read_message_body(None, sys.argv[1]))", name],
        input="piped body", capture_output=True, text=True, timeout=60, check=False)

    assert (done.returncode, done.stdout) == (0, "piped body\n"), done.stderr


@pytest.mark.platforms("posix")
def test_pipe_from_process_substitution_is_still_read():
    """``--file <(cmd)`` hands over ``/dev/fd/N``."""
    reader, writer = os.pipe()
    try:
        os.write(writer, b"piped body")
        os.close(writer)
        assert send_cmd._read_message_body(None, f"/dev/fd/{reader}") == "piped body"
    finally:
        os.close(reader)


def test_leading_tilde_is_judged_as_the_file_that_is_read(fake_home, tmp_path, monkeypatch):
    """``--file`` does not expand ``~``, so a local ``~`` folder is not the user's home."""
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    (fake_home / "auth.json").write_text("{}", encoding="utf-8")
    (tmp_path / "~").mkdir()
    (tmp_path / "~" / "auth.json").write_text("local notes", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert send_cmd._read_message_body(None, "~/auth.json") == "local notes"
