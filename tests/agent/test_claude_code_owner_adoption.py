"""Regression tests for Claude Code owner-adoption & refusal-propagation findings (#175091)."""

import time

from agent import anthropic_credentials as ac


def _enable_claude_code(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("agent.credential_sources.adopt_claude_code_login_enabled", lambda: True)
    monkeypatch.setattr("agent.credential_pool.seeding.adopt_claude_code_login_enabled", lambda: True)
    monkeypatch.setattr(ac, "read_hermes_oauth_credentials", lambda: None)


def test_claude_code_owner_matches_identical_token_pair_with_one_sided_metadata():
    """Bear 5029993671: identical non-empty token pairs match when only one store has owner metadata."""
    owner_a = ("acct-A", "org-A")
    owner_b = ("acct-B", "org-A")
    assert ac.claude_code_owner_matches(owner_a, "tok-A", "ref-A", {"accessToken": "tok-A", "refreshToken": "ref-A", "_owner": None}) is True
    assert ac.claude_code_owner_matches(None, "tok-A", "ref-A", {"accessToken": "tok-A", "refreshToken": "ref-A", "_owner": owner_a}) is True
    assert ac.claude_code_owner_matches(owner_a, "tok-A", "ref-A", {"accessToken": "tok-B", "refreshToken": "ref-B", "_owner": None}) is False
    assert ac.claude_code_owner_matches(owner_a, "tok-A", "ref-A", {"accessToken": "tok-A", "refreshToken": "ref-A", "_owner": owner_b}) is False


def test_owner_fingerprint_is_one_way_and_reload_mints_new_row_id(monkeypatch, tmp_path):
    """Bear 5029993657: load_pool replaces row id on account switch without storing raw account IDs."""
    from agent.credential_pool import load_pool
    from agent.credential_pool_bound_refresh import refresh_bound_entry

    _enable_claude_code(monkeypatch, tmp_path)
    future = int(time.time() * 1000) + 3600_000
    state = {"creds": {"accessToken": "A0", "refreshToken": "R0", "expiresAt": future, "_owner": ("acct-A", "org-A")}}
    monkeypatch.setattr(ac, "read_claude_code_credentials", lambda: state["creds"])

    pool_a = load_pool("anthropic")
    entry_a = pool_a.select()
    assert entry_a is not None
    raw_auth = (tmp_path / "auth.json").read_text(encoding="utf-8")
    assert "acct-A" not in raw_auth and "org-A" not in raw_auth

    state["creds"] = {"accessToken": "B0", "refreshToken": "RB", "expiresAt": future, "_owner": ("acct-B", "org-A")}
    pool_b = load_pool("anthropic")
    entry_b = pool_b.select()
    assert entry_b is not None and entry_b.id != entry_a.id and entry_b.access_token == "B0"
    assert refresh_bound_entry(pool_b, entry_a.id) is None
    assert pool_b.try_refresh_matching(credential_id=entry_a.id, api_key_hint="A0") is None
    assert pool_b.reclaim(entry_a.id) is None
    assert "acct-B" not in (tmp_path / "auth.json").read_text(encoding="utf-8")


def test_healthy_expired_row_and_peer_live_pool_adopt_new_account(monkeypatch, tmp_path):
    """Bear 5029993630 + 5029993636 + 5029993648 + Greptile 5030070067."""
    from agent.credential_pool import load_pool

    _enable_claude_code(monkeypatch, tmp_path)
    future = int(time.time() * 1000) + 3600_000
    state = {"creds": {"accessToken": "A0", "refreshToken": "R0", "expiresAt": 1, "_owner": ("acct-A", "org-A")}}
    monkeypatch.setattr(ac, "read_claude_code_credentials", lambda: state["creds"])

    pool1 = load_pool("anthropic")
    pool2 = load_pool("anthropic")
    old_id = pool1.entries()[0].id

    state["creds"] = {"accessToken": "B0", "refreshToken": "RB", "expiresAt": future, "_owner": ("acct-B", "org-A")}
    assert pool1.has_available() is True
    assert pool1.next_available_at() is None
    sel1 = pool1.select()
    assert sel1 is not None and sel1.id != old_id and sel1.access_token == "B0"

    sel2 = pool2.select()
    assert sel2 is not None and sel2.id == sel1.id and sel2.access_token == "B0"
    assert pool2.acquire_lease(None) == sel1.id
    pool2.release_lease(sel1.id)


def test_open_chat_bound_refresh_records_keychain_size_refusal(monkeypatch, tmp_path):
    """Greptile 5030070076: refresh_bound_entry sets capture_claude_code_refusal on Keychain size refusal."""
    from agent.credential_pool import load_pool
    from agent.credential_pool_bound_refresh import refresh_bound_entry

    _enable_claude_code(monkeypatch, tmp_path)
    oauth = {"accessToken": "A0", "refreshToken": "R0", "expiresAt": 1, "accountUuid": "acct-A", "organizationUuid": "org-A"}
    monkeypatch.setattr(ac, "read_claude_code_credentials", lambda: {**oauth, "_owner": ("acct-A", "org-A")})
    pool = load_pool("anthropic")
    entry_id = pool.entries()[0].id

    def _raise_blocked(_rt, **_kw):
        raise ac.ClaudeCodeKeychainTooLarge("acct-A", oauth)

    monkeypatch.setattr(ac, "refresh_anthropic_oauth_pure", _raise_blocked)
    monkeypatch.setattr(ac, "renewed_claude_code_login", lambda _b, _a: None)

    with ac.capture_claude_code_refusal() as refused:
        assert refresh_bound_entry(pool, entry_id) is None
        assert refused() is True


def test_peer_pool_retries_replacement_after_transient_keychain_read_failure(monkeypatch, tmp_path):
    """Greptile 5030547923 + F1: Keychain lock (returning None or stale file fallback) never permanently hides account B."""
    from agent.credential_pool import load_pool

    _enable_claude_code(monkeypatch, tmp_path)
    future = int(time.time() * 1000) + 3600_000
    stale_a = {"accessToken": "A0", "refreshToken": "R0", "expiresAt": 1, "_owner": ("acct-A", "org-A")}
    fresh_b = {"accessToken": "B0", "refreshToken": "RB", "expiresAt": future, "_owner": ("acct-B", "org-A")}
    monkeypatch.setattr(ac, "refresh_anthropic_oauth_pure", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("offline")))

    for locked_fallback in (None, stale_a, {**stale_a, "_owner": None}):
        state = {"creds": stale_a}
        monkeypatch.setattr(ac, "read_claude_code_credentials", lambda: state["creds"])
        pool1 = load_pool("anthropic")
        pool2 = load_pool("anthropic")

        state["creds"] = fresh_b
        sel1 = pool1.select()
        assert sel1 is not None and sel1.access_token == "B0"

        # Simulate locked Keychain (either None or fallback to stale file creds), then unlock.
        state["creds"] = locked_fallback
        assert pool2.select() is None

        state["creds"] = fresh_b
        sel2 = pool2.select()
        assert sel2 is not None and sel2.id == sel1.id and sel2.access_token == "B0"


def test_fallback_provider_auth_failure_not_rewritten_as_claude_code_refusal():
    """F2: when agent.provider switched to a fallback, a turn auth failure omitting result['provider'] keeps its failure_reason."""
    from gateway.run_turn_runner import _apply_claude_code_refusal_if_applicable
    from hermes_cli.auth_constants import CLAUDE_CODE_REFRESH_BLOCKED

    class _FallbackAgent:
        provider = "openrouter"

    class _AnthropicAgent:
        provider = "anthropic"

    fallback_result = {"failed": True, "failure_reason": "auth", "failure_retryable": False}
    _apply_claude_code_refusal_if_applicable(fallback_result, _FallbackAgent(), True)
    assert fallback_result["failure_reason"] == "auth"

    anthropic_result = {"failed": True, "failure_reason": "auth", "failure_retryable": True}
    _apply_claude_code_refusal_if_applicable(anthropic_result, _AnthropicAgent(), True)
    assert anthropic_result["failure_reason"] == CLAUDE_CODE_REFRESH_BLOCKED
    assert anthropic_result["failure_retryable"] is False
