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


def test_multiplexed_learn_prompt_binds_the_requested_profile(tmp_path, monkeypatch):
    """A multiplexed Desktop request names its profile: the real dispatch path accepts it and
    builds the prompt from THAT profile's ``skills.index_desc_limit`` (A→B→A), while unknown keys
    and unknown profiles are still refused."""
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    from tui_gateway import server

    root = tmp_path / "hermes_home"
    root.mkdir()
    for name, limit in (("learn-a", 200), ("learn-b", 300)):
        (root / "profiles" / name).mkdir(parents=True)
        (root / "profiles" / name / "config.yaml").write_text(f"skills:\n  index_desc_limit: {limit}\n")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(server, "_hermes_home", str(root))

    def learn(**params):
        return server.dispatch({"jsonrpc": "2.0", "id": "r", "method": "command.learn_prompt",
                                "params": {"arg": "x", **params}})

    def width(profile):
        res = learn(profile=profile)
        assert "result" in res, res
        assert res["result"]["type"] == "send"
        return {n for n in (200, 300, 60) if f"<={n} characters" in res["result"]["message"]}

    previous = is_multiplex_active()
    set_multiplex_active(True)
    try:
        assert width("learn-a") == {200}
        assert width("learn-b") == {300}
        assert width("learn-a") == {200}
        assert width(None) == {60}  # launch profile: no config → default width
        assert learn(profile="no-such-profile")["error"]["code"] == 4064
        assert learn(profile="learn-a", bogus=1)["error"]["code"] == 4000
    finally:
        set_multiplex_active(previous)
