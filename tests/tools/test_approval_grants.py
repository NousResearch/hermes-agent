"""Tests for tools/approval_grants.py — scoped, context-bound, expiring grants
(port of goose's ToolPermissionStore) — plus the approval-gate wiring and the
precedence rules (floors dominate grants; grants are arg-scoped, not pattern-scoped).
"""
from __future__ import annotations

import time

from tools import approval_grants as ag


# --- context key -----------------------------------------------------------

def test_context_key_stable_and_arg_sensitive():
    a = ag.context_key("terminal", {"command": "git status"})
    assert a == ag.context_key("terminal", {"command": "git status"})
    assert a != ag.context_key("terminal", {"command": "git push"})
    assert a != ag.context_key("execute_code", {"command": "git status"})
    # key sequence inside the dict must not matter
    assert ag.context_key("t", {"a": 1, "b": 2}) == ag.context_key("t", {"b": 2, "a": 1})


# --- store round-trip ------------------------------------------------------

def test_grant_roundtrip_scoped_to_exact_args(tmp_path):
    ag.grant("terminal", {"command": "git status"}, ttl_seconds=60, home=tmp_path)
    assert ag.is_granted("terminal", {"command": "git status"}, home=tmp_path)
    # a *different* command with the same prefix is NOT covered (no pattern semantics)
    assert not ag.is_granted("terminal", {"command": "git status --porcelain"}, home=tmp_path)
    assert not ag.is_granted("terminal", {"command": "git push"}, home=tmp_path)


def test_grant_replaces_same_key(tmp_path):
    ag.grant("terminal", {"command": "ls"}, ttl_seconds=10, home=tmp_path)
    ag.grant("terminal", {"command": "ls"}, ttl_seconds=9999, home=tmp_path)
    rows = ag.list_grants(home=tmp_path)
    assert len(rows) == 1
    assert rows[0]["expires_at"] - rows[0]["created_at"] == 9999


def test_no_ttl_means_no_expiry(tmp_path):
    ag.grant("terminal", {"command": "ls"}, ttl_seconds=None, home=tmp_path)
    assert ag.is_granted("terminal", {"command": "ls"}, home=tmp_path, now=time.time() + 10**9)


def test_expiry(tmp_path):
    ag.grant("terminal", {"command": "ls"}, ttl_seconds=30, home=tmp_path)
    now = time.time()
    assert ag.is_granted("terminal", {"command": "ls"}, home=tmp_path, now=now)
    assert not ag.is_granted("terminal", {"command": "ls"}, home=tmp_path, now=now + 31)
    # expired entries are purged from the store on read
    ag.list_grants(home=tmp_path, now=now + 31)
    assert ag.list_grants(home=tmp_path, now=now + 32) == []


def test_malformed_store_fails_closed(tmp_path):
    (tmp_path / ag.GRANTS_FILE).write_text("{not json", encoding="utf-8")
    assert not ag.is_granted("terminal", {"command": "ls"}, home=tmp_path)
    assert ag.list_grants(home=tmp_path) == []
    # wrong shape also fails closed
    (tmp_path / ag.GRANTS_FILE).write_text('{"grants": "nope"}', encoding="utf-8")
    assert ag.list_grants(home=tmp_path) == []


def test_revoke(tmp_path):
    e = ag.grant("terminal", {"command": "ls"}, ttl_seconds=60, home=tmp_path)
    assert ag.revoke(e["context_key"], home=tmp_path) is True
    assert not ag.is_granted("terminal", {"command": "ls"}, home=tmp_path)
    assert ag.revoke(e["context_key"], home=tmp_path) is False
    ag.grant("terminal", {"command": "ls"}, ttl_seconds=60, home=tmp_path)
    assert ag.revoke_all(home=tmp_path) == 1
    assert ag.list_grants(home=tmp_path) == []


def test_store_is_atomic_json(tmp_path):
    import json

    ag.grant("terminal", {"command": "ls"}, ttl_seconds=60, label="x", home=tmp_path)
    raw = json.loads((tmp_path / ag.GRANTS_FILE).read_text(encoding="utf-8"))
    assert raw["version"] == ag.SCHEMA_VERSION
    assert raw["grants"][0]["label"] == "x"
    assert not list(tmp_path.glob(".scoped_grants-*.tmp"))  # temp file renamed away


# --- approval-gate wiring --------------------------------------------------

def _patch_store(monkeypatch, tmp_path):
    monkeypatch.setattr(ag, "grants_path", lambda home=None: tmp_path / ag.GRANTS_FILE)


def test_gate_hook_scoped_to_exact_command(tmp_path, monkeypatch):
    from approval import gate as approval

    _patch_store(monkeypatch, tmp_path)
    assert approval._command_matches_scoped_grant("rm -rf ./build") is False
    ag.grant("terminal", {"command": "rm -rf ./build"}, ttl_seconds=3600, home=tmp_path)
    assert approval._command_matches_scoped_grant("rm -rf ./build") is True
    assert approval._command_matches_scoped_grant("rm -rf ./build2") is False


def test_gate_hook_store_error_fails_closed(tmp_path, monkeypatch):
    from approval import gate as approval

    def boom(home=None):
        raise RuntimeError("disk gone")

    monkeypatch.setattr(ag, "grants_path", boom)
    assert approval._command_matches_scoped_grant("rm -rf ./build") is False


def test_floor_deny_dominates_scoped_grant(tmp_path, monkeypatch):
    """Precedence (goose: Deny dominates, RequireApproval never resurrects a Deny):
    a hardline floor block still wins over a live scoped grant."""
    from approval import gate as approval

    _patch_store(monkeypatch, tmp_path)
    ag.grant("terminal", {"command": "rm -rf /"}, ttl_seconds=3600, home=tmp_path)
    assert ag.is_granted("terminal", {"command": "rm -rf /"}, home=tmp_path)
    result = approval.check_all_command_guards("rm -rf /", "local")
    assert result["approved"] is False


def test_scoped_grant_result_shape(tmp_path, monkeypatch):
    from approval import gate as approval

    _patch_store(monkeypatch, tmp_path)
    ag.grant("terminal", {"command": "rm -rf ./build"}, ttl_seconds=3600, home=tmp_path)
    result = approval._scoped_grant_result("rm -rf ./build")
    assert result["approved"] is True
    assert result["message"] is None
    assert result["pre_approved"][0]["scope"] == "scoped_grant"
