"""A local session refuses /suggestions argument forms on the prompt path too, not only through
``slash.exec``/``command.dispatch``: ``prompt.submit`` reaches the shared handler from a turn, where
no ``command_verdict`` runs. Messaging chats keep the write forms (their jobs deliver there)."""

from types import SimpleNamespace

from gateway import session_commands
from gateway.config import Platform


def _event(platform, args):
    return SimpleNamespace(
        source=SimpleNamespace(platform=platform, chat_id="chat-1"),
        get_command_args=lambda: args,
    )


def test_local_prompt_refuses_write_forms_before_the_store(monkeypatch):
    import hermes_cli.suggestions_cmd as suggestions_cmd

    called = []
    monkeypatch.setattr(suggestions_cmd, "handle_suggestions_command", lambda *a, **k: called.append(a))

    for args in ("accept 1", "dismiss 1", "catalog", "clear"):
        assert session_commands.suggestions_prompt_reply(_event(Platform.LOCAL, args)) == (
            session_commands.REFUSAL_HINTS["suggestions"]
        ), args

    assert called == []


def test_local_bare_read_and_messaging_chats_still_run_the_shared_handler(monkeypatch):
    import hermes_cli.suggestions_cmd as suggestions_cmd

    seen = []
    monkeypatch.setattr(
        suggestions_cmd, "handle_suggestions_command", lambda args, **kwargs: seen.append((args, kwargs)) or "ok"
    )

    assert session_commands.suggestions_prompt_reply(_event(Platform.LOCAL, "   ")) == "ok"
    assert session_commands.suggestions_prompt_reply(_event(Platform.TELEGRAM, "accept 1")) == "ok"

    assert [args for args, _kwargs in seen] == ["", "accept 1"]
    assert [kwargs["surface"] for _args, kwargs in seen] == ["local", "gateway"]
    assert seen[1][1]["origin"] == {
        "platform": "telegram",
        "chat_id": "chat-1",
        "chat_name": None,
        "thread_id": None,
    }
