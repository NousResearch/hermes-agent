"""``/ide`` pairs one running terminal with one explicitly confirmed editor window, and only that one."""
import re
from types import SimpleNamespace

import pytest
from acp.schema import AllowedOutcome, DeniedOutcome, TextContentBlock

from acp_adapter.gateway_server import GatewayACPAgent


class _Gateway:
    """The owner as one editor window sees it: its chat's folder, and the prompts it admitted."""

    def __init__(self, agent, cwd):
        self.agent, self.cwd, self.submitted = agent, cwd, []

    async def rpc(self, method, **params):
        if method == "session.info":
            return {"cwd": self.cwd}
        assert method == "prompt.submit"
        self.submitted.append(params["text"])
        self.agent._terminals["adm"] = {}
        return {"admission_id": "adm"}


class _Conn:
    def __init__(self):
        self.said = []

    async def session_update(self, session_id, update):
        self.said.append(update.content.text)


def _window(cwd, answer="allow_once"):
    agent = GatewayACPAgent()
    agent._gateway, agent._conn, agent.cards = _Gateway(agent, str(cwd)), _Conn(), []
    agent._snapshots["chat"] = {}

    async def ask_card(editor_id, card, options):
        agent.cards.append(card.title)
        outcome = AllowedOutcome(outcome="selected", option_id=answer) if answer else DeniedOutcome(outcome="cancelled")
        return SimpleNamespace(outcome=outcome)
    agent._ask_card = ask_card
    return agent


async def _say(window, text):
    await window.prompt([TextContentBlock(type="text", text=text)], "chat")
    return window._conn.said[-1] if window._conn.said else ""


def _terminal(tmp_path, monkeypatch, cwd, capsys):
    from hermes_cli.commands import resolve_command
    assert resolve_command("ide") is not None, "/ide is a registered command"
    from hermes_cli.ide_pairing import terminal
    monkeypatch.setenv("TERMINAL_CWD", str(cwd))
    cli = SimpleNamespace(session_id="20261217_120000_abc123", conversation_history=[{"role": "user", "content": "hi"}])
    capsys.readouterr()
    terminal.handle_ide_command(cli)
    shown = capsys.readouterr().out
    code = re.search(r"Pairing code: (\d{3}) (\d{3})", shown)
    assert code, shown
    return cli, terminal, "".join(code.groups())


@pytest.mark.asyncio
async def test_only_the_confirmed_window_reaches_the_terminal_and_disconnect_keeps_history(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    tree_a, tree_b = tmp_path / "repo", tmp_path / "repo-feature"  # two worktrees of one project
    tree_a.mkdir(), tree_b.mkdir()
    cli, terminal, code = _terminal(tmp_path, monkeypatch, tree_a, capsys)
    window_a, window_b, window_a2 = _window(tree_a), _window(tree_b), _window(tree_a)

    # The other worktree's window neither sees the offer nor can claim it with the code.
    assert "no terminal in this folder" in await _say(window_b, "/ide")
    assert "no terminal in this folder" in await _say(window_b, f"/ide {code}")
    # Pairing shows the terminal's code and happens only on the user's yes; the code is single-use.
    assert "Paired with the terminal" in await _say(window_a, "/ide")
    assert code[:3] in window_a.cards[0] and code[3:] in window_a.cards[0]
    assert "no terminal in this folder" in await _say(window_a2, f"/ide {code}")

    await _say(window_a, "selected: def handler(): ...")
    await _say(window_b, "from the other window")
    await _say(window_a2, "from a second window on the same folder")
    terminal.take_editor_context(cli)
    note = cli._pending_ide_context_note
    assert "selected: def handler(): ..." in note
    assert "other window" not in note and "second window" not in note
    assert window_a._gateway.submitted == []  # paired: the editor's text went to the terminal, not a turn here
    assert window_b._gateway.submitted == ["from the other window"]

    # Another profile's home never sees this terminal's offers.
    from hermes_cli.ide_pairing import offers_for
    terminal.handle_ide_command(SimpleNamespace(session_id="other_session"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "other-profile"))
    assert offers_for(str(tree_a)) == []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))

    assert "Disconnected" in await _say(window_a, "/ide")
    assert cli.conversation_history == [{"role": "user", "content": "hi"}]
    await _say(window_a, "back to chatting here")
    assert window_a._gateway.submitted == ["back to chatting here"]


@pytest.mark.asyncio
async def test_a_declined_code_never_pairs_and_terminal_ide_cancels_the_offer(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    cli, terminal, _code = _terminal(tmp_path, monkeypatch, tmp_path, capsys)
    window = _window(tmp_path, answer=None)
    assert (await _say(window, "/ide")).strip() == "Not paired."
    await _say(window, "still my own chat")
    assert window._gateway.submitted == ["still my own chat"]

    terminal.handle_ide_command(cli)
    assert "Pairing offer cancelled" in capsys.readouterr().out
    assert "no terminal in this folder" in await _say(window, "/ide")
