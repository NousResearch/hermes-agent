"""Tests for the ask_always bucket, the policy amendment proposal and the
guardian-LLM coverage counters (codex proposals L1, L2 and L6)."""

from __future__ import annotations

from approval import gate as approval
from tools import permission_rules as pr


def _counters() -> dict:
    return {"reviewed": 0, "approved": 0, "denied": 0, "escalated": 0, "unavailable": 0}


def test_ask_always_wins_over_ask_and_allow():
    cfg = {
        "deny": ["Bash(rm *)"],
        "ask_always": ["Bash(git push *)"],
        "ask": ["Bash(git *)"],
        "allow": ["Bash(git *)"],
    }
    assert pr.command_decision("git push origin main", cfg=cfg)[0] == "ask_always"
    assert pr.command_decision("git status", cfg=cfg)[0] == "ask"


def test_deny_still_wins_over_ask_always():
    cfg = {"deny": ["Bash(git push *)"], "ask_always": ["Bash(git push *)"]}
    assert pr.command_decision("git push origin main", cfg=cfg)[0] == "deny"


def test_propose_amendment_keeps_program_and_first_argument():
    assert pr.propose_amendment("git push origin main") == "Bash(git push *)"
    assert pr.propose_amendment("npm run build") == "Bash(npm run *)"
    assert pr.propose_amendment("ls -la") == "Bash(ls *)"


def test_propose_amendment_refuses_shells_and_interpreters():
    assert pr.propose_amendment("python script.py") is None
    assert pr.propose_amendment("bash -lc something") is None
    assert pr.propose_amendment("") is None
    assert pr.propose_amendment("two\nlines") is None


def test_always_gate_blocks_without_a_human_surface(monkeypatch):
    monkeypatch.setattr(
        pr, "_permissions_config", lambda: {"ask_always": ["Bash(git push *)"]})
    result = approval.check_all_command_guards("git push origin main", env_type="local")
    assert not result.get("approved")
    assert "ask_always" in (result.get("message") or "")


def test_always_gate_asks_with_a_fresh_key_and_proposes_the_amendment(monkeypatch):
    seen = []

    def fake_decision(spec, **kwargs):
        seen.append(kwargs["pattern_key"])
        return {"approved": True, "message": None}

    monkeypatch.setattr(approval, "_presence", lambda cb: (cb, True, False, False))
    monkeypatch.setattr(approval, "_human_decision", fake_decision)
    monkeypatch.setattr(approval, "get_current_session_key", lambda: "session-1")

    first = approval._permission_rules_always_gate(
        "git push origin main", "Bash(git push *)", None)
    second = approval._permission_rules_always_gate(
        "git push origin main", "Bash(git push *)", None)

    assert seen[0] != seen[1], "a stored scope must never match an ask_always decision"
    assert first["proposed_amendment"] == "Bash(git push *)"
    assert second["proposed_amendment"] == "Bash(git push *)"


def test_unavailable_reviewer_never_counts_as_approval(monkeypatch):
    counters = _counters()
    monkeypatch.setattr(approval, "_SMART_POLICY_COUNTERS", counters)

    def boom(*args, **kwargs):
        raise RuntimeError("reviewer down")

    monkeypatch.setattr(approval, "_smart_verdict", boom)
    result, smart_denied = approval._smart_gate(
        None, "ls", "desc", "key", ["key"], "session-1", human_present=True)
    assert result is None, "an unavailable reviewer must hand over to the human gate"
    assert smart_denied is False
    assert counters["unavailable"] == 1
    assert counters["approved"] == 0


def test_reviewer_input_is_budgeted(monkeypatch):
    counters = _counters()
    monkeypatch.setattr(approval, "_SMART_POLICY_COUNTERS", counters)
    seen = {}

    def fake_verdict(command, description, pattern_key, pattern_keys, session_key):
        seen["keys"] = list(pattern_keys)
        return "escalate"

    monkeypatch.setattr(approval, "_smart_verdict", fake_verdict)
    keys = [f"k{i}" for i in range(approval._SMART_PATTERN_BUDGET + 5)]
    approval._smart_gate(None, "ls", "desc", "key", keys, "session-1", human_present=True)
    assert len(seen["keys"]) <= approval._SMART_PATTERN_BUDGET


def test_smart_policy_stats_report_coverage(monkeypatch):
    counters = _counters()
    monkeypatch.setattr(approval, "_SMART_POLICY_COUNTERS", counters)
    counters["reviewed"] = 4
    counters["approved"] = 1
    counters["denied"] = 1
    stats = approval.smart_policy_stats()
    assert stats["decided"] == 2
    assert stats["coverage"] == 0.5
