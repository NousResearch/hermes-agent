"""learning.* RPCs honour the optional ``profile`` key, like the other profile-scoped tools RPCs."""
import os

from tui_gateway import server, launch_profile_policy
from hermes_constants import get_hermes_home_override


def test_learning_rpc_profile_round_trip(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    worker = home / "profiles" / "worker"
    for root, text in ((home, "launch-only memory"), (worker, "worker-only memory")):
        (root / "memories").mkdir(parents=True)
        (root / "memories" / "MEMORY.md").write_text(text, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    monkeypatch.setattr(server, "_hermes_home", home)
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", False)
    before_env = dict(os.environ)
    before_scope = get_hermes_home_override()

    def rpc(method, **params):
        return server.handle_request({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})

    def graph(**params):
        reply = rpc("learning.frames", cols=40, rows=15, frames=1, **params)
        assert "error" not in reply, reply
        return [n for b in reply["result"]["buckets"] for n in b["nodes"] if n["id"].startswith("memory:")]

    for profile, expected in (("default", "launch-only memory"), ("worker", "worker-only memory"),
                              ("default", "launch-only memory")):
        nodes = graph(profile=profile)
        assert [n["body"] for n in nodes] == [expected]
        detail = rpc("learning.detail", profile=profile, id=nodes[0]["id"])
        assert detail["result"]["content"] == expected, detail
        assert get_hermes_home_override() == before_scope
    assert [n["body"] for n in graph()] == ["launch-only memory"]

    node = graph(profile="worker")[0]["id"]
    assert rpc("learning.edit", profile="worker", id=node, content="worker-edited")["result"]["ok"]
    node = graph(profile="worker")[0]["id"]
    assert rpc("learning.delete", profile="worker", id=node)["result"]["ok"]
    assert graph(profile="worker") == []
    assert (home / "memories" / "MEMORY.md").read_text() == "launch-only memory"
    for profile in ("missing", "../outside"):
        for method, params in (("learning.frames", {}), ("learning.detail", {"id": node}),
                               ("learning.edit", {"id": node, "content": "wrong"}),
                               ("learning.delete", {"id": node})):
            reply = rpc(method, profile=profile, **params)
            assert reply["error"]["code"] == 4064, reply
    assert dict(os.environ) == before_env
    assert get_hermes_home_override() == before_scope
