"""A confirmed /learn is prompt construction, never general command dispatch."""


def test_learn_prompt_does_not_consult_quick_or_plugin_overrides(monkeypatch):
    from agent.learn_prompt import build_learn_prompt
    from tui_gateway import server

    def unexpected(*args, **kwargs):
        raise AssertionError("A prompt preview cannot dispatch an action")

    for stage in ("_dispatch_quick", "_dispatch_plugin", "_dispatch_skill"):
        monkeypatch.setattr(server, stage, unexpected)
    result = server._methods["command.learn_prompt"]("id", {"arg": "the example"})
    assert result["result"] == {"type": "send", "message": build_learn_prompt("the example")}
