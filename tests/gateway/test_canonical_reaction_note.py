"""A user reaction on a Desktop/webapp chat reaches the model on the next turn.

The TUI stdio path assembles the reaction note in
``tui_gateway.methods_prompt._pending_reaction_notes``; the canonical gateway path
(Desktop app and webapp sessions, ``GatewayTurnPrepareMixin._hmwa_prepare_turn``) never
assembled it, so a reaction stayed persisted, never announced and never stamped seen (#175651).
"""

from gateway.config import GatewayConfig
from gateway.run import GatewayRunner
from gateway.session import SessionStore
from tests.fixtures.storage_seed import seed_messages, seed_session


def _runner(tmp_path, monkeypatch, reactions=True):
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "model: test\ndisplay:\n  message_reactions: %s\n" % ("true" if reactions else "false"),
        encoding="utf-8")
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.session_store = SessionStore(sessions_dir=tmp_path / "sessions", config=runner.config)
    return runner


def _reaction_on_assistant_message(runner, key):
    store = runner.session_store._persistence_for_key(key)
    seed_session(store, key, "test")
    rows = seed_messages(store, key,
                         {"role": "user", "content": "how do i center a div"},
                         {"role": "assistant", "content": "use flexbox"})
    store.messages.set_reaction(key, rows[1], "👍", author="user")
    return store


def test_canonical_reaction_note_annotates_the_next_turn_once(tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    _reaction_on_assistant_message(runner, "react-canonical-1")

    first = runner._reaction_sidecar_note("react-canonical-1")
    assert first == '[The user reacted 👍 to your message: "use flexbox"]'
    assert runner._reaction_sidecar_note("react-canonical-1") == ""


def test_reaction_toggle_off_leaves_reactions_unseen(tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch, reactions=False)
    _reaction_on_assistant_message(runner, "react-canonical-2")

    assert runner._reaction_sidecar_note("react-canonical-2") == ""
    # The toggle only gates the annotation: the reaction is still pending once it is on.
    (tmp_path / "config.yaml").write_text(
        "model: test\ndisplay:\n  message_reactions: true\n", encoding="utf-8")
    assert runner._reaction_sidecar_note("react-canonical-2") == (
        '[The user reacted 👍 to your message: "use flexbox"]')
