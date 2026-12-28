"""A dashboard read never returns a save that is only partly written: it waits for the rest of it.

Each case stops a real save between two of its writes, sends the read, and looks at what the read answers."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import hermes_yaml as yaml
import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.web_routers import memory_providers
from hermes_cli.web_routers.save_gate import SAVE_GATE, SaveGate
from hermes_constants import get_hermes_home
from tests.waiting import wait_until

_DEADLINE_S = 20

_PROVIDER = """
from agent.memory_provider import MemoryProvider


class Notes(MemoryProvider):
    name = "notes"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def get_tool_schemas(self):
        return []

    def get_config_schema(self):
        return [{"key": "label", "description": "Label"}]


def register(ctx):
    ctx.register_memory_provider(Notes())
"""


@pytest.fixture
def client(_isolate_hermes_home):
    return TestClient(web_server.app, headers={web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN})


@pytest.fixture
def pool():
    pool = ThreadPoolExecutor(4)
    yield pool
    pool.shutdown(wait=False)


@pytest.fixture
def pause(monkeypatch):
    """``pause(module, name, before=n)`` stops the save on its *n*-th call of that function."""
    reached, release = threading.Event(), threading.Event()

    def install(module, name, *, before=1, result=None):
        real, calls = getattr(module, name), []

        def paused(*args, **kwargs):
            calls.append(name)
            if len(calls) == before:
                reached.set()
                assert release.wait(_DEADLINE_S * 2)
            return result if result is not None else real(*args, **kwargs)

        monkeypatch.setattr(module, name, paused)

    install.reached, install.release = reached, release
    yield install
    release.set()


def _read_during(client, pool, pause, monkeypatch, save, path):
    """The answer to a GET of *path* sent while *save* is stopped half-way, and the save's response."""
    at_gate, enter = threading.Event(), SAVE_GATE.read

    def read():
        at_gate.set()
        return enter()

    monkeypatch.setattr(SAVE_GATE, "read", read)
    saving = pool.submit(save)
    assert pause.reached.wait(_DEADLINE_S)
    reading = pool.submit(client.get, path)
    wait_until(lambda: at_gate.is_set() or reading.done(), timeout=_DEADLINE_S, what="the read to answer or wait")
    pause.release.set()
    response = reading.result(_DEADLINE_S)
    assert response.status_code == 200, response.text
    return response.json(), saving.result(_DEADLINE_S)


def test_env_keys_of_one_tool_appear_together(client, pool, pause, monkeypatch):
    from hermes_cli import config
    keys = {"BROWSERBASE_API_KEY": "bb-key", "BROWSERBASE_PROJECT_ID": "bb-project"}
    pause(config, "save_env_value", before=2)
    env, saved = _read_during(client, pool, pause, monkeypatch, lambda: client.put(
        "/api/tools/toolsets/browser/env", json={"env": keys}), "/api/env")
    assert saved.status_code == 200, saved.text
    assert [env[key]["is_set"] for key in keys] == [True, True]


@pytest.fixture
def browserbase(monkeypatch):
    """``browserbase(home)``: a config there that refers to both Browserbase keys, saved as "old"."""
    def install(home):
        home.mkdir(parents=True, exist_ok=True)
        (home / ".env").write_text("BROWSERBASE_API_KEY=old\nBROWSERBASE_PROJECT_ID=old\n", encoding="utf-8")
        refs = {"key": "${BROWSERBASE_API_KEY}", "project": "${BROWSERBASE_PROJECT_ID}", "vault": "${NOTES_VAULT_KEY}"}
        (home / "config.yaml").write_text(
            yaml.safe_dump({"mcp_servers": {"bb": {"command": "bb", "env": refs}}}), encoding="utf-8")

    for name in ("BROWSERBASE_API_KEY", "BROWSERBASE_PROJECT_ID"):
        monkeypatch.setenv(name, "old")
    return install


@pytest.mark.parametrize("profile", ["", "p1"])
def test_config_values_read_from_env_change_together(client, pool, pause, monkeypatch, browserbase, profile):
    from hermes_cli import config
    browserbase(get_hermes_home() / "profiles" / profile if profile else get_hermes_home())
    query = f"?profile={profile}" if profile else ""
    pause(config, "save_env_value", before=2)
    seen, saved = _read_during(client, pool, pause, monkeypatch, lambda: client.put(
        f"/api/tools/toolsets/browser/env{query}",
        json={"env": {"BROWSERBASE_API_KEY": "new", "BROWSERBASE_PROJECT_ID": "new"}}), f"/api/config{query}")
    assert saved.status_code == 200, saved.text
    env = seen["mcp_servers"]["bb"]["env"]
    assert (env["key"], env["project"]) == ("new", "new")


def test_a_config_read_keeps_what_the_secret_sources_supplied_without_a_second_pull(client, monkeypatch, browserbase):
    from hermes_cli import env_loader
    home, pulls = get_hermes_home() / "profiles" / "p1", []
    browserbase(home)
    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", lambda home: pulls.append(home) or {})
    monkeypatch.setattr(env_loader, "get_secret_source_record", lambda _home: ({"NOTES_VAULT_KEY": "kept"}, frozenset()))
    response = client.get("/api/config?profile=p1")
    assert response.json()["mcp_servers"]["bb"]["env"]["vault"] == "kept"
    assert pulls == [home]  # the scope entry's


@pytest.mark.parametrize("path", ["/api/config", "/api/config/raw"])
def test_an_mcp_server_appears_with_its_token(client, pool, pause, monkeypatch, path):
    from hermes_cli import mcp_config
    monkeypatch.setenv("MCP_NOTES_API_KEY", "")
    pause(mcp_config, "_save_mcp_server")  # its token is in .env by now
    seen, saved = _read_during(client, pool, pause, monkeypatch, lambda: client.post("/api/mcp/servers", json={
        "name": "notes", "url": "https://example.com/mcp", "auth": "header", "bearer_token": "tok"}), path)
    assert saved.status_code == 200, saved.text
    config = seen if path == "/api/config" else yaml.safe_load(seen["yaml"])
    token = "tok" if path == "/api/config" else "${MCP_NOTES_API_KEY}"
    assert config["mcp_servers"]["notes"]["headers"]["Authorization"] == f"Bearer {token}"


def test_an_endpoint_key_appears_with_the_task_that_uses_it(client, pool, pause, monkeypatch):
    from hermes_cli import config
    from hermes_cli.config_secret_refs import aux_api_key_env
    monkeypatch.setenv(aux_api_key_env("vision"), "")
    pause(config, "save_config")  # its key is in .env by now
    seen, saved = _read_during(client, pool, pause, monkeypatch, lambda: client.post("/api/model/set", json={
        "scope": "auxiliary", "task": "vision", "provider": "custom", "model": "m",
        "base_url": "http://127.0.0.1:9/v1", "api_key": "sk-local", "confirm_expensive_model": True}), "/api/config")
    assert saved.status_code == 200, saved.text
    assert seen["auxiliary"]["vision"]["api_key"] == "sk-local"


def test_messaging_platform_keys_appear_together(client, pool, pause, monkeypatch):
    from hermes_cli import config
    from hermes_cli.web_routers import messaging
    monkeypatch.setattr(messaging, "_apply_platform_live", lambda *_: {"applied": True})
    keys = {"TELEGRAM_BOT_TOKEN": "123456:" + "a" * 35, "TELEGRAM_ALLOWED_USERS": "42"}
    pause(config, "save_env_value", before=2)
    env, saved = _read_during(client, pool, pause, monkeypatch, lambda: client.put(
        "/api/messaging/platforms/telegram", json={"env": keys, "enabled": True}), "/api/env")
    assert saved.status_code == 200, saved.text
    assert [env[key]["is_set"] for key in keys] == [True, True]


@pytest.mark.parametrize("path", ["/api/config", "/api/config/raw"])
def test_memory_provider_settings_appear_with_its_activation(client, pool, pause, monkeypatch, path):
    plugin = get_hermes_home() / "plugins" / "notes"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text(_PROVIDER, encoding="utf-8")
    # Its settings live in config.yaml, so they and the activation are two saves of one file.
    pause(memory_providers, "_require_memory_provider_ready")
    seen, saved = _read_during(client, pool, pause, monkeypatch, lambda: client.put(
        "/api/memory/providers/notes/config", json={"values": {"label": "work"}}), path)
    assert saved.status_code == 200, saved.text
    memory = seen["memory"] if path == "/api/config" else yaml.safe_load(seen["yaml"])["memory"]
    assert (memory["notes"]["label"], memory["provider"]) == ("work", "notes")


@pytest.mark.parametrize(("method", "body", "left"), [
    ("PUT", {"key": "OPENROUTER_API_KEY", "value": "sk-new-value"}, "sk-new-value"),
    ("DELETE", {"key": "OPENROUTER_API_KEY"}, None)])
def test_a_changed_key_and_its_config_copy_change_together(client, pool, pause, monkeypatch, method, body, left):
    from hermes_cli import credential_lifecycle
    home = get_hermes_home()
    (home / ".env").write_text("OPENROUTER_API_KEY=sk-old-value\n", encoding="utf-8")
    (home / "config.yaml").write_text("model:\n  default: vendor/m\n  api_key: sk-old-value\n", encoding="utf-8")
    pause(credential_lifecycle, "_scrub_config_yaml_mirrors")
    seen, saved = _read_during(
        client, pool, pause, monkeypatch, lambda: client.request(method, "/api/env", json=body), "/api/config/raw")
    assert saved.status_code == 200, saved.text
    assert yaml.safe_load(seen["yaml"])["model"].get("api_key") == left


@pytest.mark.parametrize("path", ["/api/skills/content?name=demo", "/api/skills"])
def test_a_skill_edit_its_scan_rejects_is_never_shown(client, pool, pause, monkeypatch, path):
    from tools import skill_manager_tool
    skill = get_hermes_home() / "skills" / "demo" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    text = "---\nname: demo\ndescription: {}\n---\nbody\n"
    skill.write_text(text.format("kept"), encoding="utf-8")
    pause(skill_manager_tool, "_security_scan_skill", result="Security scan blocked this skill")
    seen, saved = _read_during(client, pool, pause, monkeypatch, lambda: client.put(
        "/api/skills/content", json={"name": "demo", "content": text.format("rejected")}), path)
    assert saved.status_code == 400
    assert "kept" in str(seen) and "rejected" not in str(seen)


def test_a_skill_keeps_its_name_while_a_rename_is_rejected(client, pool, pause, monkeypatch):
    from tools import skill_manager_tool
    skill = get_hermes_home() / "skills" / "folder" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    text = "---\nname: {}\ndescription: d\n---\nbody\n"
    skill.write_text(text.format("demo"), encoding="utf-8")
    pause(skill_manager_tool, "_security_scan_skill", result="Security scan blocked this skill")
    seen, saved = _read_during(client, pool, pause, monkeypatch, lambda: client.put(  # asserts a 200, not a 404
        "/api/skills/content", json={"name": "demo", "content": text.format("other")}), "/api/skills/content?name=demo")
    assert saved.status_code == 400
    assert seen["content"] == text.format("demo")


def test_reads_run_together_and_a_save_waits_for_them(pool):
    gate, together, leave = SaveGate(), threading.Barrier(2), threading.Event()
    order = []

    def read():
        with gate.read():
            together.wait(_DEADLINE_S)  # passes only with both reads inside
            assert leave.wait(_DEADLINE_S)
            order.append("read")

    def save():
        with gate.save():
            order.append("save")

    def late_read():
        with gate.read():
            order.append("late read")

    reads = [pool.submit(read) for _ in range(2)]
    wait_until(lambda: gate._reads == 2, timeout=_DEADLINE_S)
    saving = pool.submit(save)
    wait_until(lambda: gate._saving, timeout=_DEADLINE_S, what="the save to queue")
    late = pool.submit(late_read)
    leave.set()
    for future in (*reads, saving, late):
        future.result(_DEADLINE_S)
    assert order == ["read", "read", "save", "late read"]


def test_a_save_that_fails_lets_reads_through(pool):
    gate = SaveGate()
    with pytest.raises(OSError, match="disk full"), gate.save():
        raise OSError("disk full")

    def read():
        with gate.read():
            return "read"

    assert pool.submit(read).result(_DEADLINE_S) == "read"
