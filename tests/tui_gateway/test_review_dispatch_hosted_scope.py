"""``command.dispatch`` answers /memory and /skills reviews in this process, from the local profile's staged writes
and config, and it is where Desktop and the TUI go when ``slash.exec`` fails. A hosted caller is refused before
either is read; a local one still reviews. These run the real RPC dispatch."""

import queue
from contextlib import nullcontext

import pytest

import hermes_cli.config as config_mod
from agent.runtime_scope import bind_state
from approval import write_approval as wa
from hermes_cli.plugins import discover_plugins
from hermes_constants import get_hermes_home
from hermes_scope import LOCAL_OWNER, LOCAL_TENANT, Fence, Principal, Scope
from tools import memory_tool
from tui_gateway import server

SID = "review-scope"
REFUSED = "not available to a hosted agent"
SKILL = "---\nname: local-skill\ndescription: Use when testing staged review.\n---\n\nLOCAL-BODY\n"
CONFIG = """memory: {write_approval: true}
skills: {write_approval: true}
quick_commands:
  mm: {type: alias, target: /memory approve}
  ss: {type: alias, target: /skills approve}
"""


def _hosted():
    ana = Principal("ana")
    return bind_state(Scope("acme", "bot", ana, owner=ana, can_administer=True))


def _hosted_turn():
    ana = Principal("ana")
    return bind_state(Scope("acme", "bot", ana, owner=ana, can_administer=False).for_turn("s", "t", Fence(1, 2)))


def _local():
    return bind_state(Scope(LOCAL_TENANT, str(get_hermes_home()), LOCAL_OWNER), hydrate_secrets=False)


class _Client:
    def __init__(self):
        self.replies = queue.Queue()

    def write(self, frame):
        if frame.get("id") == 1:
            self.replies.put(frame)
        return True


def _rpc(method, **params):
    """One request as a client sends it, whether the handler answers inline or on the RPC pool."""
    client = _Client()
    reply = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, client)
    return reply or client.replies.get(timeout=60)


def _dispatch(name, arg="", **params):
    return _rpc("command.dispatch", **{"session_id": SID, "name": name, "arg": arg, **params})


def _desktop(command, session_id=SID):
    """Desktop's ``runExec``: slash.exec, then command.dispatch when it fails; an alias runs its target."""
    name, _, arg = command.lstrip("/").partition(" ")
    reply = _rpc("slash.exec", session_id=session_id, command=command.lstrip("/"))
    fell_back = "error" in reply
    if fell_back:
        reply = _dispatch(name, arg, session_id=session_id)
    result = reply.get("result") or {}
    if result.get("type") == "alias":
        return _desktop(f"{result['target']} {arg}".strip(), session_id)
    return reply, fell_back


def _files():
    home = get_hermes_home()
    paths = [home / "config.yaml", *(p for d in ("pending", "memories", "skills") for p in (home / d).rglob("*"))]
    return {str(p.relative_to(home)): p.read_bytes() for p in paths if p.is_file()}


@pytest.fixture
def staged(monkeypatch):
    """The local profile's gates (on), one staged write of each kind, and a live session."""
    home = get_hermes_home()
    monkeypatch.setattr(server, "_hermes_home", home)
    (home / "config.yaml").write_text(CONFIG, encoding="utf-8")
    discover_plugins()
    monkeypatch.setitem(server._sessions, SID, {"agent": None, "session_key": SID, "history": [], "slash_worker": None})
    return {
        "memory": wa.stage_write(wa.MEMORY, {"action": "add", "target": "memory", "content": "LOCAL-FACT"},
                                 summary="LOCAL-PRIVATE memory", origin="foreground")["id"],
        "skills": wa.stage_write(wa.SKILLS, {"action": "create", "name": "local-skill", "content": SKILL},
                                 summary="LOCAL-PRIVATE skill", origin="foreground")["id"]}


@pytest.fixture
def reads(monkeypatch):
    """Each config, pending-write and memory-store access a refused request must not make."""
    calls = []

    def spy(owner, name):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: calls.append(name) or real(*a, **k))
    for name in ("write_approval_enabled", "pending_count", "list_pending", "get_pending", "discard_pending",
                 "_pending_dir"):
        spy(wa, name)
    spy(config_mod, "load_config")
    spy(server, "_load_cfg")
    spy(server, "_write_config_key")
    spy(memory_tool, "load_on_disk_store")
    return calls


REVIEWS = [
    ("memory", ""), ("memory", "pending"), ("/MEMORY", " Pending"), ("memory", "approve {id}"),
    ("memory", "apply all"), ("memory", "reject {id}"), ("memory", "drop all"), ("memory", "approval"),
    ("memory", "approval off"), ("memory", "mode off"), ("memory", "nonsense"),
    ("skills", "pending"), ("/SKILLS", "\tPENDING"), ("skills", "diff {id}"), ("skills", "approve {id}"),
    ("skills", "approve all"), ("skills", "reject {id}"), ("skills", "approval"), ("skills", "approval off"),
]


@pytest.mark.parametrize("scope", [_hosted, _hosted_turn])
@pytest.mark.parametrize(("name", "arg"), REVIEWS)
def test_a_hosted_review_reads_and_changes_nothing_local(staged, reads, scope, name, arg):
    subsystem = name.lstrip("/").lower()
    before = _files()
    with scope():
        reply = _dispatch(name, arg.format(id=staged[subsystem]))
    assert reply["result"]["type"] == "exec", reply
    output = reply["result"]["output"]
    # The refusal names the feature, so each command asks for its own.
    assert output.startswith(f"/{subsystem} is {REFUSED}")
    assert {"memory": "builtin memory", "skills": "host's skills"}[subsystem] in output
    assert reads == [] and _files() == before


@pytest.mark.parametrize("params", [{"session_id": "gone"}, {"session_id": "", "profile": "b"}])
@pytest.mark.parametrize("name", ["memory", "skills"])
def test_a_hosted_review_without_a_live_session_is_refused_too(staged, reads, name, params):
    with _hosted():
        assert REFUSED in _dispatch(name, "approve all", **params)["result"]["output"]
    assert reads == []


@pytest.mark.parametrize("scope", [_hosted, _hosted_turn])
@pytest.mark.parametrize("params", [{}, {"queued": True}, {"interrupted": True}, {"_hosted_task": {}}])
def test_a_hosted_prompt_refuses_before_voice_session_and_worker_access(monkeypatch, scope, params):
    touched = []

    def stop(*args, **kwargs):
        touched.append(True)
        return {"result": {"voice_stopped": True}}

    monkeypatch.setattr(server, "_typed_stop_phrase_response", stop)
    monkeypatch.setattr(server, "_sess_nowait", stop)
    with scope():
        reply = _rpc("prompt.submit", session_id=SID, text="stop", **params)
    assert not touched
    assert REFUSED in reply["error"]["message"]


@pytest.mark.parametrize("command", ["/skills pending", "SKILLS\tdiff example", "skills approve all",
                                     "/skills apply all", "/skills DENY all", "skills drop all", "skills mode off"])
def test_slash_reviews_refuse_before_the_named_profile_is_selected(staged, reads, command):
    server._sessions[SID]["profile_home"] = str(get_hermes_home() / "profiles" / "named")
    with _hosted_turn():
        reply = _rpc("slash.exec", session_id=SID, command=command)
    assert REFUSED in reply["result"]["output"] and reads == []


@pytest.mark.parametrize("command", ["/memory approve all", "/skills approve all", "/mm all", "/ss all"])
def test_a_hosted_desktop_fallback_or_alias_approves_nothing(staged, command):
    before = _files()
    with _hosted():
        reply, fell_back = _desktop(command, session_id="gone")
        assert not fell_back
        assert REFUSED in reply["result"]["output"]
        assert REFUSED in _desktop(command)[0]["result"]["output"]
    assert _files() == before


@pytest.mark.parametrize("scope", [nullcontext, _local, _hosted], ids=["unscoped", "local", "hosted"])
@pytest.mark.parametrize("arg", ["", "install demo", "search x", "browse", "apply all", "mode off"])
def test_skills_outside_the_review_keep_the_routing_refusal(staged, scope, arg):
    before = _files()
    with scope():
        error = _dispatch("skills", arg)["error"]
    assert error["code"] == 4018 and error["message"].endswith("skill command: skills")
    assert _files() == before


@pytest.mark.parametrize("scope", [nullcontext, _local], ids=["unscoped", "local"])
def test_a_local_review_still_lists_applies_and_toggles(staged, scope, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("no worker")
    monkeypatch.setattr(server, "_SlashWorker", broken)  # what sends a local Desktop to the fallback

    def run(command):
        reply, fell_back = _desktop(command)
        assert fell_back
        return reply["result"]["output"]
    with scope():
        for name in ("memory", "skills"):
            assert "LOCAL-PRIVATE" in run(f"/{name} pending")
        assert "LOCAL-BODY" in run(f"/skills diff {staged['skills']}")
        assert "Approved 1 memory write(s)." in run(f"/mm {staged['memory']}")
        assert "Approved 1 skills write(s)." in run(f"/ss {staged['skills']}")
        for name in ("memory", "skills"):
            assert f"{name}.write_approval set to 'off'." in run(f"/{name} approval off")
            assert not wa.write_approval_enabled(name) and wa.pending_count(name) == 0
    assert memory_tool.load_on_disk_store().memory_entries == ["LOCAL-FACT"]
    assert any(body == SKILL.encode() for path, body in _files().items() if path.endswith("SKILL.md"))


@pytest.mark.parametrize("name", ["memory", "skills"])
def test_a_local_reject_drops_the_write_unapplied(staged, name):
    with _local():
        assert "Rejected" in _dispatch(name, f"reject {staged[name]}")["result"]["output"]
    assert wa.pending_count(name) == 0
    assert not any("LOCAL-" in body.decode() for path, body in _files().items()
                   if path.startswith(("memories", "skills")))
