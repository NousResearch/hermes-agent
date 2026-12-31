"""/archive in the classic CLI against a real session owner, and ``hermes sessions unarchive`` undoing it."""

from types import SimpleNamespace

from hermes_cli.gateway_client import GatewayRPCError
from hermes_cli.sessions_cmd import _cmd_unarchive
from tests.hermes_cli import test_branch_command as branch

owner, store, gateway_cli = branch.owner, branch.store, branch.gateway_cli


def _archive(cli):
    from cli import HermesCLI
    HermesCLI._cmd_archive(cli, "/archive")


def test_archive_hides_the_chat_opens_a_new_one_and_unarchive_restores_it(owner, gateway_cli, capsys):
    branch._persist_history(owner, gateway_cli)
    old, sessions = gateway_cli.session_id, owner.persistence.sessions
    _archive(gateway_cli)

    gateway_cli.new_session.assert_called_once_with()
    assert sessions.get(old).archived
    hint = capsys.readouterr().out.split("sessions unarchive ")[1].split("`")[0]

    assert _cmd_unarchive(SimpleNamespace(session_ids=[hint, "nope"]), persistence=owner.persistence) == 1
    assert not sessions.get(old).archived


def test_archive_keeps_the_chat_when_empty_cancelled_or_refused(owner, gateway_cli, store, monkeypatch, capsys):
    history, gateway_cli.conversation_history = gateway_cli.conversation_history, []
    _archive(gateway_cli)
    assert "Nothing to archive" in capsys.readouterr().out

    gateway_cli.conversation_history = history
    gateway_cli._confirm_destructive_slash.return_value = None
    _archive(gateway_cli)

    def refuse(_sid):
        raise GatewayRPCError("unsupported_command", data={"detail": "/archive runs in the telegram chat"})

    gateway_cli._confirm_destructive_slash.return_value = "once"
    monkeypatch.setattr(store, "archive_session", refuse)
    _archive(gateway_cli)

    assert "/archive runs in the telegram chat" in capsys.readouterr().out
    gateway_cli.new_session.assert_not_called()
    assert not owner.persistence.sessions.get(gateway_cli.session_id).archived
