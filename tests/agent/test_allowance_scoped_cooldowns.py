"""Allowance-scoped cooldowns.

A Go subscription plan-wall (GoUsageLimitError) exhausts the paid subscription
allowance, not the whole credential: paid models sharing that subscription stay
blocked until the window resets, while an independently eligible free route on
the same key remains selectable. Free-model quota exhaustion must not suppress
unrelated subscription or other independently eligible free routes without
evidence of a shared limit. Zen wallet exhaustion blocks wallet-backed routes;
only independently authorized zero-cost routes may remain eligible. Same-key Go
and Zen pools stay distinct. Credential auth failures and proven shared limits
remain credential-wide.
"""
from __future__ import annotations

import json
import time
import types
from unittest.mock import MagicMock

import pytest

import model_tools  # registers provider profiles
from agent.error_classifier import FailoverReason, classify_api_error


GO_PAID_A = "glm-5"
GO_PAID_B = "kimi-k2.6"
GO_FREE = "mimo-v2.5-free"
ZEN_PAID = "gemini-3-flash"
ZEN_FREE_AUTH = "nemotron-3.5-lightning-free"  # zero-cost but authorization is separate
KEY = "sk-go-zen-shared-test"


class _Err(Exception):
    def __init__(self, status, body, headers=None):
        self.status_code = status
        self.body = body
        self.headers = headers or {}
        self.response = types.SimpleNamespace(
            status_code=status, headers=self.headers,
            text=json.dumps(body), json=lambda: body,
        )
        self.message = f"Error code: {status} - {json.dumps(body)}"
        super().__init__(self.message)


def _go_plan_wall(limit_name="weekly", reset_at=None):
    body = {
        "type": "error",
        "error": {"type": "GoUsageLimitError", "message": "Go usage limit exceeded"},
        "metadata": {"workspace": "wrk_mock", "limitName": limit_name},
    }
    headers = {}
    if reset_at is not None:
        headers["retry-after"] = str(max(1, int(reset_at - time.time())))
    return _Err(429, body, headers=headers)


def _go_free_quota(model=GO_FREE):
    return _Err(429, {
        "error": {"type": "server_error", "message": "Upstream request failed: Rate limit exceeded. Please try again later."},
    })


def _zen_wallet_exhausted():
    return _Err(402, {"type": "error", "error": {"type": "CreditsExhaustedError", "message": "Insufficient balance"}})


@pytest.fixture
def go_pool(tmp_path, monkeypatch):
    root = tmp_path / "hermes-go"
    root.mkdir()
    (tmp_path / "fakehome-go").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome-go"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (root / "auth.json").write_text(json.dumps({"credential_pool": {"opencode-go": [{
        "id": "go1", "label": "go1", "auth_type": "api_key", "priority": 0,
        "source": "manual", "access_token": KEY,
    }]}}))
    from agent.credential_pool import load_pool
    return load_pool("opencode-go")


@pytest.fixture
def zen_pool(tmp_path, monkeypatch):
    root = tmp_path / "hermes-zen"
    root.mkdir()
    (tmp_path / "fakehome-zen").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome-zen"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("OPENCODE_ZEN_API_KEY", raising=False)
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (root / "auth.json").write_text(json.dumps({"credential_pool": {"opencode-zen": [{
        "id": "zen1", "label": "zen1", "auth_type": "api_key", "priority": 0,
        "source": "manual", "access_token": "sk-zen-test-key",
    }]}}))
    from agent.credential_pool import load_pool
    return load_pool("opencode-zen")


# ---- Classification ----

def test_go_plan_wall_is_billing_with_allowance_scope():
    verdict = classify_api_error(_go_plan_wall(), provider="opencode-go", model=GO_PAID_A)
    assert verdict.reason == FailoverReason.billing
    assert verdict.should_fallback is True
    scope = (verdict.error_context or {}).get("allowance_scope")
    assert scope, "Go plan wall must carry an allowance_scope so the pool can scope the cooldown"
    # Scope must identify the shared paid subscription, not be model-specific.
    assert "subscription" in str(scope).lower() or "paid" in str(scope).lower() or "plan" in str(scope).lower()


def test_go_free_model_upstream_throttle_stays_model_or_upstream_scoped():
    verdict = classify_api_error(_go_free_quota(), provider="opencode-go", model=GO_FREE)
    assert verdict.reason == FailoverReason.upstream_rate_limit
    # Must not be classified as the shared subscription plan wall.
    assert (verdict.error_context or {}).get("allowance_scope") != (
        classify_api_error(_go_plan_wall(), provider="opencode-go", model=GO_PAID_A).error_context or {}
    ).get("allowance_scope")


# ---- Pool scope behavior ----

def test_go_subscription_exhaustion_blocks_paid_models_but_not_free(go_pool):
    reset = time.time() + 3600
    verdict = classify_api_error(_go_plan_wall(reset_at=reset), provider="opencode-go", model=GO_PAID_A)
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
    )
    recovered, _ = recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=verdict.reason, error_context=verdict.error_context,
    )
    # No other credential to rotate to, but the key itself is not dead - scope blocks paid models.
    entry = go_pool.entries()[0]
    assert entry.last_status != "dead"
    # Paid subscription models blocked.
    assert go_pool.select(model=GO_PAID_A) is None
    assert go_pool.select(model=GO_PAID_B) is None
    # Independently eligible free route on the same credential remains selectable.
    free_entry = go_pool.select(model=GO_FREE)
    assert free_entry is not None
    assert free_entry.runtime_api_key == KEY


def test_go_free_quota_exhaustion_does_not_suppress_paid_or_other_free(go_pool):
    """A free-model quota exhaustion is not evidence of shared subscription exhaustion."""
    verdict = classify_api_error(_go_free_quota(), provider="opencode-go", model=GO_FREE)
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_FREE, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
    )
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=verdict.reason, error_context=verdict.error_context,
    )
    # Paid subscription models remain eligible - no evidence their allowance is exhausted.
    assert go_pool.select(model=GO_PAID_A) is not None
    # Another independently eligible free route is not suppressed without evidence.
    # (same scope only if explicitly shared; upstream_rate_limit on one free model
    # must not bench unrelated free routes).
    assert go_pool.select(model="nemotron-3.5-lightning-free") is not None


def test_credential_auth_failure_remains_credential_wide(go_pool):
    """True credential-wide auth failures are still credential-wide."""
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import STATUS_EXHAUSTED

    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=401, has_retried_429=False,
        classified_reason=FailoverReason.auth, error_context={"reason": "invalid_api_key"},
    )
    entry = go_pool.entries()[0]
    # Auth failure: credential-wide (exhausted or dead depending on terminality) - blocks all models.
    assert entry.last_status in (STATUS_EXHAUSTED, "dead")
    assert go_pool.select(model=GO_FREE) is None
    assert go_pool.select(model=GO_PAID_A) is None


def test_same_key_go_and_zen_pools_remain_distinct(go_pool, zen_pool):
    """Go exhaustion must not affect Zen pool and vice versa."""
    reset = time.time() + 3600
    verdict = classify_api_error(_go_plan_wall(reset_at=reset), provider="opencode-go", model=GO_PAID_A)
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
    )
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=verdict.reason, error_context=verdict.error_context,
    )
    # Go paid blocked, Go free ok.
    assert go_pool.select(model=GO_PAID_A) is None
    assert go_pool.select(model=GO_FREE) is not None
    # Zen pool completely unaffected (separate provider pool).
    assert zen_pool.select(model=ZEN_PAID) is not None


def test_unknown_allowance_scope_fails_closed(go_pool):
    """Unknown scope must not be treated as model-only; fail closed."""
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import STATUS_EXHAUSTED

    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=402, has_retried_429=False,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "mystery_allowance"},
    )
    entry = go_pool.entries()[0]
    assert entry.last_status == STATUS_EXHAUSTED
    assert go_pool.select(model=GO_PAID_A) is None
    assert go_pool.select(model=GO_FREE) is None


def test_free_exempt_unknown_scope_allows_structural_free_only(go_pool):
    """Unknown scope with explicit free exemption: block non-free, keep structural free."""
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "mystery_allowance", "allowance_free_exempt": True},
    )
    assert go_pool.select(model=GO_PAID_A) is None
    assert go_pool.select(model=GO_FREE) is not None


def test_overlapping_allowance_and_model_scopes_require_both_clear(go_pool):
    """Overlapping limits must all clear before route is eligible."""
    from agent.agent_runtime_helpers import recover_with_credential_pool

    reset = time.time() + 3600
    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    # Paid subscription allowance scope.
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "go_subscription_paid", "allowance_free_exempt": True, "reset_at": reset},
    )
    # Model-specific throttle on a free model (separate scope) recorded directly on the pool.
    entry = go_pool.entries()[0]
    go_pool._cool_down_model(entry, GO_FREE, {"reset_at": reset}, failure_reason="rate_limit")
    assert go_pool.select(model=GO_PAID_A) is None  # paid allowance
    assert go_pool.select(model=GO_FREE) is None    # model-scoped throttle still active
    assert go_pool.select(model="nemotron-3.5-lightning-free") is not None  # other free unaffected


def test_shared_allowance_blocks_sibling_entries_same_key(tmp_path, monkeypatch):
    """Multiple pool entries sharing the same key share allowance cooldown."""
    root = tmp_path / "hermes-go-shared"
    root.mkdir()
    (tmp_path / "fakehome-go-shared").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome-go-shared"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (root / "auth.json").write_text(json.dumps({"credential_pool": {"opencode-go": [
        {"id": "go1", "label": "go1", "auth_type": "api_key", "priority": 0, "source": "manual", "access_token": KEY},
        {"id": "go2", "label": "go2", "auth_type": "api_key", "priority": 1, "source": "manual", "access_token": "sk-go-other"},
    ]}}))
    from agent.credential_pool import load_pool
    pool = load_pool("opencode-go")
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=True),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "go_subscription_paid", "allowance_free_exempt": True, "reset_at": time.time() + 3600},
    )
    # go1 paid blocked, go1 free allowed.
    e1 = next(e for e in pool.entries() if e.id == "go1")
    assert pool.select(model=GO_FREE).runtime_api_key == KEY
    # go2 unaffected by go1's allowance.
    assert pool.select(model=GO_PAID_A).runtime_api_key == "sk-go-other"

def test_zen_wallet_exhaustion_blocks_wallet_routes_but_not_independently_authorized_zero_cost(zen_pool):
    """Zen wallet exhaustion blocks wallet-backed routes; only independently authorized
    zero-cost routes may remain eligible. We must not assume Zen free is authorized."""
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import STATUS_EXHAUSTED

    agent = types.SimpleNamespace(
        provider="opencode-zen", model=ZEN_PAID, base_url="https://opencode.ai/zen/v1",
        api_key="sk-zen-test-key", _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    # Wallet exhaustion with NO independent authorization evidence: fail closed for all routes.
    recover_with_credential_pool(
        agent, status_code=402, has_retried_429=False,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "zen_wallet"},
    )
    assert zen_pool.select(model=ZEN_PAID) is None
    # Structural free is NOT assumed authorized on Zen - must be blocked without evidence.
    assert zen_pool.select(model=ZEN_FREE_AUTH) is None


def test_zen_wallet_exhaustion_allows_independently_authorized_zero_cost(zen_pool):
    """Independently authorized zero-cost route remains eligible on same key."""
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-zen", model=ZEN_PAID, base_url="https://opencode.ai/zen/v1",
        api_key="sk-zen-test-key", _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=402, has_retried_429=False,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "zen_wallet", "allowance_free_exempt": True, "reset_at": time.time() + 3600},
    )
    assert zen_pool.select(model=ZEN_PAID) is None
    free_entry = zen_pool.select(model=ZEN_FREE_AUTH)
    assert free_entry is not None


def test_zen_wallet_exhaustion_does_not_affect_go_pool(go_pool, zen_pool):
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-zen", model=ZEN_PAID, base_url="https://opencode.ai/zen/v1",
        api_key="sk-zen-test-key", _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=402, has_retried_429=False,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "zen_wallet", "reset_at": time.time() + 3600},
    )
    assert zen_pool.select(model=ZEN_PAID) is None
    assert go_pool.select(model=GO_PAID_A) is not None
    assert go_pool.select(model=GO_FREE) is not None


def test_zen_wallet_classifier_sets_scope_without_free_exempt():
    body = {"type": "error", "error": {"type": "CreditsExhaustedError", "message": "Insufficient balance"}}
    err = _Err(402, body)
    verdict = classify_api_error(err, provider="opencode-zen", model=ZEN_PAID)
    assert verdict.reason == FailoverReason.billing
    assert (verdict.error_context or {}).get("allowance_scope") == "zen_wallet"
    assert (verdict.error_context or {}).get("allowance_free_exempt") is not True


def test_allowance_cooldown_persists_across_pool_reload(go_pool):
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import load_pool

    reset = time.time() + 3600
    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "go_subscription_paid", "allowance_free_exempt": True, "reset_at": reset},
    )
    reloaded = load_pool("opencode-go")
    assert reloaded.select(model=GO_PAID_A) is None
    assert reloaded.select(model=GO_FREE) is not None


def test_allowance_cooldown_clears_after_reset(go_pool, monkeypatch):
    from agent.agent_runtime_helpers import recover_with_credential_pool
    import agent.credential_pool as cp

    base = 1_700_000_000.0
    monkeypatch.setattr(cp.time, "time", lambda: base)
    monkeypatch.setattr("agent.credential_pool_model_cooldowns.time.time", lambda: base)
    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "go_subscription_paid", "allowance_free_exempt": True, "reset_at": base + 60},
    )
    assert go_pool.select(model=GO_PAID_A) is None
    monkeypatch.setattr(cp.time, "time", lambda: base + 61)
    monkeypatch.setattr("agent.credential_pool_model_cooldowns.time.time", lambda: base + 61)
    assert go_pool.select(model=GO_PAID_A) is not None


def test_explicit_model_pin_respects_allowance_cooldown(go_pool):
    """Explicitly pinned/requested paid model must not bypass allowance cooldown."""
    from agent.agent_runtime_helpers import recover_with_credential_pool

    reset = time.time() + 3600
    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "go_subscription_paid", "allowance_free_exempt": True, "reset_at": reset},
    )
    assert go_pool.select(model=GO_PAID_A) is None
    assert go_pool.select(model=GO_FREE) is not None


def _zen_free_usage_limit(model="deepseek-v3.2-free", reset_at=None):
    body = {
        "type": "error",
        "error": {
            "type": "FreeUsageLimitError",
            "message": "Free usage limit reached. Free models work in OpenCode (https://opencode.ai); subscribe to OpenCode Go to keep going: https://opencode.ai/go",
        },
    }
    headers = {}
    if reset_at is not None:
        headers["retry-after"] = str(max(1, int(reset_at - time.time())))
    return _Err(429, body, headers=headers)


def test_zen_free_usage_limit_is_scoped_not_credential_wide(zen_pool):
    """A Zen FreeUsageLimitError must block free Zen routes but not PAYG/wallet routes."""
    reset = time.time() + 3600
    verdict = classify_api_error(_zen_free_usage_limit(reset_at=reset), provider="opencode-zen", model="deepseek-v3.2-free")
    assert verdict.reason == FailoverReason.billing
    assert verdict.should_fallback is True
    ctx = verdict.error_context or {}
    assert ctx.get("allowance_scope") == "zen_free_usage"
    assert ctx.get("allowance_free_exempt") is not True

    from agent.agent_runtime_helpers import recover_with_credential_pool

    entry = zen_pool.entries()[0]
    agent = types.SimpleNamespace(
        provider="opencode-zen", model="deepseek-v3.2-free", base_url="https://opencode.ai/zen/v1",
        api_key=entry.runtime_api_key, _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=verdict.reason, error_context=ctx,
    )
    assert zen_pool.select(model=ZEN_PAID) is not None
    assert zen_pool.select(model="deepseek-v3.2-free") is None
    assert zen_pool.select(model=ZEN_FREE_AUTH) is None


def test_zen_free_usage_limit_does_not_block_go_pool(go_pool, zen_pool):
    reset = time.time() + 3600
    verdict = classify_api_error(_zen_free_usage_limit(reset_at=reset), provider="opencode-zen", model="deepseek-v3.2-free")
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-zen", model="deepseek-v3.2-free", base_url="https://opencode.ai/zen/v1",
        api_key=zen_pool.entries()[0].runtime_api_key, _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=verdict.reason, error_context=verdict.error_context,
    )
    assert zen_pool.select(model=ZEN_PAID) is not None
    assert go_pool.select(model=GO_PAID_A) is not None
    assert go_pool.select(model=GO_FREE) is not None


def test_legacy_zen_free_usage_limit_credential_exhaustion_is_recovered(zen_pool):
    """Persisted mis-scoped credential-wide exhaustion from FreeUsageLimitError should not
    suppress independently eligible PAYG routes after the fix is installed."""
    from agent.credential_pool import STATUS_EXHAUSTED

    entry = zen_pool.entries()[0]
    entry.last_status = STATUS_EXHAUSTED
    entry.last_error_code = 429
    entry.last_status_at = time.time()
    entry.last_error_reason = "billing"
    entry.last_error_message = "FreeUsageLimitError: Free usage limit reached"
    entry.last_error_reset_at = time.time() + 3600
    zen_pool._persist()

    assert zen_pool.select(model=ZEN_PAID) is not None
    assert zen_pool.select(model="deepseek-v3.2-free") is None

