"""ETag/304 for ``GET /api/profiles`` and per-call multiplexer probe dedupe in ``list_profiles``."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient


def _make_profiles(home: Path, count: int) -> None:
    home.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        p = home / "profiles" / f"agent-{i:02d}"
        p.mkdir(parents=True, exist_ok=True)
        (p / "config.yaml").write_text("model:\n  provider: openai\n  default: gpt-4o\n", encoding="utf-8")


def test_list_profiles_deduplicates_host_multiplexer_probes_per_call(monkeypatch, tmp_path):
    from gateway import host_topology, status as gw_status
    from hermes_cli import profiles as profiles_mod

    home = tmp_path / "home"
    _make_profiles(home, 8)
    monkeypatch.setenv("HERMES_HOME", str(home))

    pid_calls = 0
    real_pid = gw_status.live_gateway_pid_for_home

    def _count_pid(root):
        nonlocal pid_calls
        pid_calls += 1
        return real_pid(root)

    monkeypatch.setattr(gw_status, "live_gateway_pid_for_home", _count_pid)

    with patch.object(host_topology, "_from_host_record", wraps=host_topology._from_host_record) as host_rec:
        rows = profiles_mod.list_profiles(lazy_skill_count=True)
        assert len(rows) == 9
        first_pid_calls = pid_calls
        first_host_calls = host_rec.call_count

        # A second list_profiles call starts a fresh scope and still probes live once.
        profiles_mod.list_profiles(lazy_skill_count=True)
        second_pid_calls = pid_calls - first_pid_calls
        second_host_calls = host_rec.call_count - first_host_calls

    assert first_pid_calls == 1, f"expected 1 live_gateway_pid_for_home call, got {first_pid_calls}"
    assert first_host_calls == 1, f"expected 1 _from_host_record call, got {first_host_calls}"
    assert second_pid_calls == 1, f"second call must probe fresh (got {second_pid_calls})"
    assert second_host_calls == 1, f"second call must probe fresh (got {second_host_calls})"


def test_list_profiles_respects_per_profile_monkeypatch_and_fresh_state(monkeypatch, tmp_path):
    from hermes_cli import profiles as profiles_mod

    home = tmp_path / "home"
    _make_profiles(home, 3)
    monkeypatch.setenv("HERMES_HOME", str(home))

    running = {"agent-01"}
    monkeypatch.setattr(profiles_mod, "_check_gateway_running", lambda p: p.name in running)
    monkeypatch.setattr(profiles_mod, "_served_by_running_multiplexer", lambda name: name == "agent-02")

    first = {p.name: p.gateway_running for p in profiles_mod.list_profiles(lazy_skill_count=True)}
    assert first == {"default": False, "agent-00": False, "agent-01": True, "agent-02": True}

    running.clear()
    second = {p.name: p.gateway_running for p in profiles_mod.list_profiles(lazy_skill_count=True)}
    assert second == {"default": False, "agent-00": False, "agent-01": False, "agent-02": True}


def test_get_api_profiles_emits_etag_returns_304_and_invalidates_on_change(monkeypatch, tmp_path):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    home = tmp_path / "home"
    _make_profiles(home, 2)
    monkeypatch.setenv("HERMES_HOME", str(home))

    client = TestClient(app)
    headers = {_SESSION_HEADER_NAME: _SESSION_TOKEN}

    r1 = client.get("/api/profiles", headers=headers)
    assert r1.status_code == 200
    etag1 = r1.headers.get("etag")
    assert etag1 and etag1.startswith('"')
    assert r1.headers.get("cache-control") == "no-cache"
    assert len(r1.json()["profiles"]) == 3

    r2 = client.get("/api/profiles", headers={**headers, "If-None-Match": etag1})
    assert r2.status_code == 304
    assert r2.content == b""
    assert r2.headers.get("etag") == etag1
    assert "accept-encoding" in r2.headers.get("vary", "").lower()

    # Adding a new profile changes the body and invalidates the ETag immediately.
    new_p = home / "profiles" / "agent-02"
    new_p.mkdir(parents=True)
    (new_p / "config.yaml").write_text("model:\n  provider: openai\n  default: gpt-4o\n", encoding="utf-8")

    r3 = client.get("/api/profiles", headers={**headers, "If-None-Match": etag1})
    assert r3.status_code == 200
    assert r3.headers.get("etag") != etag1
    assert len(r3.json()["profiles"]) == 4


def test_list_profiles_endpoint_direct_call_without_request_returns_dict(monkeypatch, tmp_path):
    import asyncio
    from hermes_cli.web_routers.profiles import list_profiles_endpoint

    home = tmp_path / "home"
    _make_profiles(home, 1)
    monkeypatch.setenv("HERMES_HOME", str(home))

    body = asyncio.run(list_profiles_endpoint())
    assert isinstance(body, dict)
    assert "profiles" in body and "unfinished_deletes" in body
