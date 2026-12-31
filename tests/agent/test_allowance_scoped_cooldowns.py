"""Allowance-scoped cooldowns.

A Go subscription plan-wall (GoUsageLimitError) exhausts the paid subscription
allowance, not the whole credential: paid models sharing that subscription stay
blocked until the window resets, while an independently eligible free route on
the same key remains selectable. Free-model quota exhaustion must not suppress
unrelated subscription or other independently eligible free routes without
evidence of a shared limit. Zen wallet exhaustion blocks wallet-backed routes;
only independently authorized zero-cost routes may remain eligible. Same-key Go
and Zen pools stay distinct even when sharing the same HERMES_HOME and API key.
Credential auth failures and proven shared limits remain credential-wide.
"""
from __future__ import annotations

import json
import time
import types
from contextlib import contextmanager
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


def _init_home(tmp_path, monkeypatch, pool_data: dict):
    root = tmp_path / "hermes-home"
    root.mkdir(exist_ok=True)
    fake_home = tmp_path / "fake-home"
    fake_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_ZEN_API_KEY", raising=False)
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (root / "auth.json").write_text(json.dumps({"credential_pool": pool_data}))
    return root


@pytest.fixture
def go_pool(tmp_path, monkeypatch):
    _init_home(tmp_path, monkeypatch, {"opencode-go": [{
        "id": "go1", "label": "go1", "auth_type": "api_key", "priority": 0,
        "source": "manual", "access_token": KEY,
    }]})
    from agent.credential_pool import load_pool
    return load_pool("opencode-go")


@pytest.fixture
def zen_pool(tmp_path, monkeypatch):
    _init_home(tmp_path, monkeypatch, {"opencode-zen": [{
        "id": "zen1", "label": "zen1", "auth_type": "api_key", "priority": 0,
        "source": "manual", "access_token": KEY,
    }]})
    from agent.credential_pool import load_pool
    return load_pool("opencode-zen")


@pytest.fixture
def shared_go_zen_pools(tmp_path, monkeypatch):
    """Both opencode-go and opencode-zen in the same HERMES_HOME using the identical API key."""
    _init_home(tmp_path, monkeypatch, {
        "opencode-go": [{
            "id": "go1", "label": "go1", "auth_type": "api_key", "priority": 0,
            "source": "manual", "access_token": KEY,
        }],
        "opencode-zen": [{
            "id": "zen1", "label": "zen1", "auth_type": "api_key", "priority": 0,
            "source": "manual", "access_token": KEY,
        }],
    })
    from agent.credential_pool import load_pool
    return load_pool("opencode-go"), load_pool("opencode-zen")


# ---- Classification ----

def test_go_plan_wall_is_billing_with_allowance_scope():
    verdict = classify_api_error(_go_plan_wall(), provider="opencode-go", model=GO_PAID_A)
    assert verdict.reason == FailoverReason.billing
    assert verdict.should_fallback is True
    scope = (verdict.error_context or {}).get("allowance_scope")
    assert scope, "Go plan wall must carry an allowance_scope so the pool can scope the cooldown"
    assert "subscription" in str(scope).lower() or "paid" in str(scope).lower() or "plan" in str(scope).lower()


def test_go_free_model_upstream_throttle_stays_model_or_upstream_scoped():
    verdict = classify_api_error(_go_free_quota(), provider="opencode-go", model=GO_FREE)
    assert verdict.reason == FailoverReason.upstream_rate_limit
    assert (verdict.error_context or {}).get("allowance_scope") != (
        classify_api_error(_go_plan_wall(), provider="opencode-go", model=GO_PAID_A).error_context or {}
    ).get("allowance_scope")


# ---- End-to-end turn recovery & auxiliary recovery propagation ----

def test_go_plan_wall_propagates_through_turn_recovery_to_fallback_probe(go_pool):
    """Real GoUsageLimitError through recover_after_classification -> _candidate_pool_exhausted."""
    from agent.agent_runtime_helpers import extract_api_error_context, recover_with_credential_pool
    from agent.chat_completion_helpers import _candidate_pool_exhausted
    from agent.turn_recovery import TurnRetryState, recover_after_classification

    reset = time.time() + 3600
    err = _go_plan_wall(reset_at=reset)
    extracted = extract_api_error_context(err)
    assert "allowance_scope" not in extracted
    classified = classify_api_error(err, provider="opencode-go", model=GO_PAID_A)

    agent = types.SimpleNamespace(
        provider="opencode-go", model=GO_PAID_A, base_url="https://opencode.ai/zen/go/v1",
        api_key=KEY, api_mode="chat_completions", log_prefix="",
        _credential_pool=go_pool, _credential_pool_entry_id="go1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
        _try_strip_image_parts_from_tool_messages=lambda *_a, **_k: False,
    )
    agent._recover_with_credential_pool = lambda **kw: recover_with_credential_pool(agent, **kw)
    retry = TurnRetryState(has_retried_429=True)
    retry_now, recovered = recover_after_classification(
        agent, err, classified, retry,
        status_code=429, error_context=extracted, messages=[], api_messages=[],
    )
    assert retry_now is False and recovered is False
    # Sibling paid fallback is detected as exhausted; free route on the same key stays eligible.
    assert _candidate_pool_exhausted(agent, "opencode-go", GO_PAID_B) is True
    assert _candidate_pool_exhausted(agent, "opencode-go", GO_FREE) is False
    assert go_pool.select(model=GO_PAID_B) is None
    assert go_pool.select(model=GO_FREE) is not None


def test_go_plan_wall_propagates_through_aux_pool_recovery(go_pool, monkeypatch):
    """Real GoUsageLimitError through auxiliary_client._recover_provider_pool keeps free routes eligible."""
    from agent import auxiliary_client as ac

    monkeypatch.setattr(ac, "load_pool", lambda _provider: go_pool)
    monkeypatch.setattr(ac, "_evict_cached_clients", lambda _provider: None)

    reset = time.time() + 3600
    err = _go_plan_wall(reset_at=reset)
    recovered = ac._recover_provider_pool("opencode-go", err, failed_api_key=KEY)
    assert recovered is False  # single key: cannot rotate paid model to another key
    entry = go_pool.entries()[0]
    assert entry.last_status not in ("exhausted", "dead")
    assert "allowance:go_subscription_paid" in (entry.model_cooldowns or {})
    assert go_pool.select(model=GO_PAID_A) is None
    assert go_pool.select(model=GO_PAID_B) is None
    free_entry = go_pool.select(model=GO_FREE)
    assert free_entry is not None
    assert free_entry.runtime_api_key == KEY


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
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=verdict.reason, error_context=verdict.error_context,
    )
    entry = go_pool.entries()[0]
    assert entry.last_status != "dead"
    assert go_pool.select(model=GO_PAID_A) is None
    assert go_pool.select(model=GO_PAID_B) is None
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
    assert go_pool.select(model=GO_PAID_A) is not None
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
    assert entry.last_status in (STATUS_EXHAUSTED, "dead")
    assert go_pool.select(model=GO_FREE) is None
    assert go_pool.select(model=GO_PAID_A) is None


def test_same_key_go_and_zen_pools_remain_distinct(shared_go_zen_pools):
    """Go exhaustion must not affect Zen pool even when sharing the same HERMES_HOME and API key."""
    go_pool, zen_pool = shared_go_zen_pools
    assert go_pool.entries()[0].runtime_api_key == zen_pool.entries()[0].runtime_api_key == KEY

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
    assert go_pool.select(model=GO_PAID_A) is None
    assert go_pool.select(model=GO_FREE) is not None
    assert zen_pool.select(model=ZEN_PAID) is not None
    assert zen_pool.select(model=ZEN_FREE_AUTH) is not None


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


def test_free_exempt_expiry_blocks_free_models_when_non_exempt_refusal_extends_scope(zen_pool, monkeypatch):
    """An expired :free_exempt timestamp must not keep exempting free routes once a later
    non-exempt refusal extends the same allowance scope."""
    from agent.agent_runtime_helpers import recover_with_credential_pool

    base = 1_700_000_000.0
    monkeypatch.setattr(time, "time", lambda: base)

    agent = types.SimpleNamespace(
        provider="opencode-zen", model=ZEN_PAID, base_url="https://opencode.ai/zen/v1",
        api_key=KEY, _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    # Earlier exempt refusal sets both allowance:zen_wallet and :free_exempt to base + 100.
    recover_with_credential_pool(
        agent, status_code=402, has_retried_429=False,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "zen_wallet", "allowance_free_exempt": True, "reset_at": base + 100},
    )
    # Later non-exempt refusal extends allowance:zen_wallet to base + 500 without extending :free_exempt.
    recover_with_credential_pool(
        agent, status_code=402, has_retried_429=False,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "zen_wallet", "reset_at": base + 500},
    )
    # Before t1: exemption is still active, so free route is allowed while paid is blocked.
    monkeypatch.setattr(time, "time", lambda: base + 50)
    assert zen_pool.select(model=ZEN_PAID) is None
    assert zen_pool.select(model=ZEN_FREE_AUTH) is not None

    # After t1 and before t2: exemption expired, so free route is now blocked too.
    monkeypatch.setattr(time, "time", lambda: base + 150)
    assert zen_pool.select(model=ZEN_PAID) is None
    assert zen_pool.select(model=ZEN_FREE_AUTH) is None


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
    recover_with_credential_pool(
        agent, status_code=429, has_retried_429=True,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "go_subscription_paid", "allowance_free_exempt": True, "reset_at": reset},
    )
    entry = go_pool.entries()[0]
    go_pool._cool_down_model(entry, GO_FREE, {"reset_at": reset}, failure_reason="rate_limit")
    assert go_pool.select(model=GO_PAID_A) is None
    assert go_pool.select(model=GO_FREE) is None
    assert go_pool.select(model="nemotron-3.5-lightning-free") is not None


def test_shared_allowance_blocks_sibling_entries_same_key(tmp_path, monkeypatch):
    """Multiple pool entries sharing the same API key share allowance cooldown while distinct keys stay eligible."""
    _init_home(tmp_path, monkeypatch, {"opencode-go": [
        {"id": "go1", "label": "go1", "auth_type": "api_key", "priority": 0, "source": "manual", "access_token": KEY},
        {"id": "go1_alias", "label": "go1_alias", "auth_type": "api_key", "priority": 1, "source": "manual", "access_token": KEY},
        {"id": "go2", "label": "go2", "auth_type": "api_key", "priority": 2, "source": "manual", "access_token": "sk-go-other"},
    ]})
    from agent.agent_runtime_helpers import recover_with_credential_pool
    from agent.credential_pool import load_pool
    from agent.credential_pool_model_cooldowns import cooldown_blocks_model

    pool = load_pool("opencode-go")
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
    by_id = {e.id: e for e in pool.entries()}
    # Both go1 and its same-key sibling go1_alias block paid routes and allow free routes.
    assert cooldown_blocks_model(by_id["go1"], GO_PAID_A) is True
    assert cooldown_blocks_model(by_id["go1_alias"], GO_PAID_A) is True
    assert cooldown_blocks_model(by_id["go1_alias"], GO_PAID_B) is True
    assert cooldown_blocks_model(by_id["go1"], GO_FREE) is False
    assert cooldown_blocks_model(by_id["go1_alias"], GO_FREE) is False
    assert pool.select(model=GO_FREE).id == "go1"
    # Paid selection skips both go1 and go1_alias and lands on distinct key go2.
    assert pool.select(model=GO_PAID_A).id == "go2"
    assert pool.select(model=GO_PAID_A).runtime_api_key == "sk-go-other"


def test_model_cooldown_until_model_less_excludes_entitlement_bench(go_pool):
    """Retain main's guarantee: model-less callers exclude year-long entitlement benches (#156377)."""
    from agent.credential_pool_errors import COOLDOWN_KIND_ENTITLEMENT
    from agent.credential_pool_model_cooldowns import model_cooldown_until

    entry = go_pool.entries()[0]
    go_pool._cool_down_model(entry, GO_PAID_A, {}, failure_reason="model_entitlement")
    updated = go_pool.entries()[0]
    assert (updated.model_cooldown_kinds or {}).get(GO_PAID_A) == COOLDOWN_KIND_ENTITLEMENT
    assert model_cooldown_until(updated, GO_PAID_A) is not None
    assert model_cooldown_until(updated, None) is None


def test_allowance_cooldown_records_kind_and_respects_usage_window_cap(go_pool, monkeypatch):
    """Allowance scopes keep model_cooldown_kinds and clamp absurdly distant resets to MODEL_USAGE_WINDOW_CAP_SECONDS."""
    from agent.credential_pool_errors import COOLDOWN_KINDS
    from agent.credential_pool_model_cooldowns import MODEL_USAGE_WINDOW_CAP_SECONDS

    base = 1_700_000_000.0
    monkeypatch.setattr(time, "time", lambda: base)
    entry = go_pool.entries()[0]
    far_future = base + 365 * 24 * 60 * 60
    go_pool._cool_down_model(
        entry, GO_PAID_A,
        {"allowance_scope": "go_subscription_paid", "allowance_free_exempt": True, "reset_at": far_future},
        failure_reason="billing", status_code=429,
    )
    updated = go_pool.entries()[0]
    assert (updated.model_cooldown_kinds or {}).get("allowance:go_subscription_paid") in COOLDOWN_KINDS
    assert updated.model_cooldowns["allowance:go_subscription_paid"] == pytest.approx(
        base + MODEL_USAGE_WINDOW_CAP_SECONDS, abs=1.0,
    )


def test_zen_wallet_exhaustion_blocks_wallet_routes_but_not_independently_authorized_zero_cost(zen_pool):
    """Zen wallet exhaustion blocks wallet-backed routes; structural free is not assumed authorized."""
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-zen", model=ZEN_PAID, base_url="https://opencode.ai/zen/v1",
        api_key=KEY, _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=402, has_retried_429=False,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "zen_wallet"},
    )
    assert zen_pool.select(model=ZEN_PAID) is None
    assert zen_pool.select(model=ZEN_FREE_AUTH) is None


def test_zen_wallet_exhaustion_allows_independently_authorized_zero_cost(zen_pool):
    """Independently authorized zero-cost route remains eligible on same key."""
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-zen", model=ZEN_PAID, base_url="https://opencode.ai/zen/v1",
        api_key=KEY, _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
        _swap_credential=MagicMock(return_value=False),
        _is_entitlement_failure=lambda *_a, **_k: False,
    )
    recover_with_credential_pool(
        agent, status_code=402, has_retried_429=False,
        classified_reason=FailoverReason.billing,
        error_context={"allowance_scope": "zen_wallet", "allowance_free_exempt": True, "reset_at": time.time() + 3600},
    )
    assert zen_pool.select(model=ZEN_PAID) is None
    assert zen_pool.select(model=ZEN_FREE_AUTH) is not None


def test_zen_wallet_exhaustion_does_not_affect_go_pool(shared_go_zen_pools):
    go_pool, zen_pool = shared_go_zen_pools
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-zen", model=ZEN_PAID, base_url="https://opencode.ai/zen/v1",
        api_key=KEY, _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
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
    verdict = classify_api_error(_zen_wallet_exhausted(), provider="opencode-zen", model=ZEN_PAID)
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

    base = 1_700_000_000.0
    monkeypatch.setattr(time, "time", lambda: base)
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
    monkeypatch.setattr(time, "time", lambda: base + 61)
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


def test_zen_free_usage_limit_does_not_block_go_pool(shared_go_zen_pools):
    go_pool, zen_pool = shared_go_zen_pools
    reset = time.time() + 3600
    verdict = classify_api_error(_zen_free_usage_limit(reset_at=reset), provider="opencode-zen", model="deepseek-v3.2-free")
    from agent.agent_runtime_helpers import recover_with_credential_pool

    agent = types.SimpleNamespace(
        provider="opencode-zen", model="deepseek-v3.2-free", base_url="https://opencode.ai/zen/v1",
        api_key=KEY, _credential_pool=zen_pool, _credential_pool_entry_id="zen1",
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


def test_legacy_zen_free_usage_limit_from_real_extractor_is_recovered(zen_pool):
    """Persisted legacy row produced by extract_api_error_context + pool._mark_exhausted
    (which records last_error_reason='FreeUsageLimitError') migrates cleanly."""
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.credential_pool import load_pool

    reset = time.time() + 3600
    err = _zen_free_usage_limit(reset_at=reset)
    extracted = extract_api_error_context(err)
    assert extracted.get("reason") == "FreeUsageLimitError"

    entry = zen_pool.entries()[0]
    zen_pool._mark_exhausted(entry, 429, extracted, failure_reason="billing")
    reloaded = load_pool("opencode-zen")
    assert reloaded.entries()[0].last_error_reason == "FreeUsageLimitError"

    assert reloaded.select(model=ZEN_PAID) is not None
    assert reloaded.select(model="deepseek-v3.2-free") is None
    assert reloaded.select(model=ZEN_FREE_AUTH) is None


_ZEN_FREE = "deepseek-v3.2-free"
_ZEN_SCOPE = "allowance:zen_free_usage"
_NOW = 1_800_000_000.0
_RESET = _NOW + 3600
_LEGACY_FREE = {
    "last_status": "exhausted", "last_status_at": _NOW - 10,
    "last_error_code": 429, "last_error_reason": "FreeUsageLimitError",
    "last_error_message": "FreeUsageLimitError: Free usage limit reached",
    "last_error_reset_at": _RESET,
}


@pytest.fixture
def zen_legacy_store(zen_pool, monkeypatch):
    from hermes_constants import get_hermes_home

    monkeypatch.setattr(time, "time", lambda: _NOW)
    path = get_hermes_home() / "auth.json"
    row = json.loads(path.read_bytes())["credential_pool"]["opencode-zen"][0]
    return path, {**row, **_LEGACY_FREE}


def _store_zen_rows(path, *rows):
    path.write_text(json.dumps({"credential_pool": {"opencode-zen": list(rows)}}))


def _stored_zen_rows(path):
    return {row["id"]: row for row in json.loads(path.read_bytes())["credential_pool"]["opencode-zen"]}


@pytest.mark.parametrize("first", [ZEN_PAID, _ZEN_FREE])
@pytest.mark.parametrize("existing_free", [None, _RESET - 15, _RESET + 15])
def test_zen_legacy_migration_merges_deadlines_and_preserves_failback(zen_legacy_store, monkeypatch, first, existing_free):
    from agent.credential_pool import load_pool

    path, legacy = zen_legacy_store
    other = "other-paid-model"
    legacy["model_cooldowns"] = {other: _RESET + 60}
    if existing_free is not None:
        legacy["model_cooldowns"][_ZEN_SCOPE] = existing_free
    fallback = dict(id="fallback", priority=1, source="manual", access_token="synthetic-other-key")
    _store_zen_rows(path, legacy, fallback)
    pool = load_pool("opencode-zen")

    selected = pool.select(model=first)
    assert selected.id == (legacy["id"] if first == ZEN_PAID else "fallback")
    assert pool.select(model=ZEN_PAID).id == legacy["id"]
    assert pool.reclaim(legacy["id"], model=_ZEN_FREE) is None
    assert pool.reclaim(legacy["id"], model=other) is None
    until = max(_RESET, existing_free or 0)
    stored = _stored_zen_rows(path)[legacy["id"]]
    assert stored["last_status"] == "ok"
    assert stored["last_error_code"] is None
    assert stored["model_cooldowns"] == {other: _RESET + 60, _ZEN_SCOPE: until}

    before_row = _stored_zen_rows(path)[legacy["id"]]
    before_bytes = path.read_bytes()
    reloaded = load_pool("opencode-zen")
    assert reloaded.choose(model=ZEN_PAID).id == legacy["id"]
    assert reloaded.choose(model=_ZEN_FREE).id == "fallback"
    assert path.read_bytes() == before_bytes  # read-only choose never rewrites
    assert reloaded.select(model=ZEN_PAID).id == legacy["id"]
    assert reloaded.select(model=_ZEN_FREE).id == "fallback"
    after_row = _stored_zen_rows(path)[legacy["id"]]
    # Only request_count advances on select(); no remigration rewrites cooldowns or status_cleared_at.
    assert after_row["status_cleared_at"] == before_row["status_cleared_at"]
    assert after_row["model_cooldowns"] == before_row["model_cooldowns"]
    assert after_row["last_status"] == "ok"
    monkeypatch.setattr(time, "time", lambda: until + 1)
    assert reloaded.reclaim(legacy["id"], model=_ZEN_FREE) is not None
    assert reloaded.reclaim(legacy["id"], model=other) is None


@pytest.mark.parametrize(("status", "code", "reason"), [
    ("exhausted", 401, "auth"), ("dead", 401, "auth"), ("exhausted", 402, "billing"),
])
def test_zen_legacy_migration_preserves_same_key_refusals(zen_legacy_store, status, code, reason):
    from agent.credential_pool import load_pool

    path, legacy = zen_legacy_store
    sibling = {**legacy, "id": "sibling", "priority": 1, "last_status": status,
               "last_error_code": code, "last_error_reason": reason,
               "last_error_message": "independent refusal",
               "last_status_at": _NOW - 2 * 86400 if status == "dead" else _NOW - 1}
    healthy = {**sibling, "id": "healthy", "priority": 2, "last_status": "ok"}
    _store_zen_rows(path, legacy, sibling, healthy)
    pool = load_pool("opencode-zen")

    assert pool.choose(model=ZEN_PAID) is None
    assert pool.select(model=ZEN_PAID) is None
    assert pool.select(model=_ZEN_FREE) is None
    saved = _stored_zen_rows(path)
    assert saved[legacy["id"]]["last_status"] == "ok"
    assert saved["sibling"]["model_cooldowns"][_ZEN_SCOPE] == _RESET
    assert saved["healthy"]["model_cooldowns"][_ZEN_SCOPE] == _RESET
    assert {field: saved["sibling"][field] for field in _LEGACY_FREE} == {
        field: sibling[field] for field in _LEGACY_FREE
    }


@pytest.mark.parametrize(("code", "reason"), [(401, "auth"), (429, "billing")])
def test_zen_legacy_migration_respects_newer_disk_refusal(zen_legacy_store, monkeypatch, code, reason):
    from agent import credential_pool
    from hermes_cli import auth as auth_mod
    from hermes_cli.auth import write_credential_pool

    path, legacy = zen_legacy_store
    _store_zen_rows(path, legacy)
    warm = credential_pool.load_pool("opencode-zen")
    assert warm.choose(model=ZEN_PAID).id == legacy["id"]
    newer = {**legacy, "last_status_at": _NOW - 1, "last_error_code": code,
             "last_error_reason": reason, "last_error_message": "unrecognized refusal",
             "model_cooldowns": {"concurrent-model": _RESET + 60}}
    lock = auth_mod._auth_store_lock
    peer_snapshots = []
    peer_triggered = False

    @contextmanager
    def peer_writes_before_lock(*args, **kwargs):
        nonlocal peer_triggered
        if not peer_triggered:
            peer_triggered = True
            write_credential_pool("opencode-zen", [newer])
            peer_snapshots.append(path.read_bytes())
        with lock(*args, **kwargs):
            yield

    monkeypatch.setattr(auth_mod, "_auth_store_lock", peer_writes_before_lock)
    assert warm.commit(legacy["id"], model=ZEN_PAID) is None
    assert warm.choose(model=ZEN_PAID) is None
    assert warm.select(model=_ZEN_FREE) is None
    assert peer_snapshots == [path.read_bytes()]


def test_zen_legacy_choice_is_read_only_and_commit_merges_peer_scopes(zen_legacy_store):
    from agent.credential_pool import load_pool

    path, legacy = zen_legacy_store
    _store_zen_rows(path, legacy)
    warm = load_pool("opencode-zen")
    before = path.read_bytes()
    (entry,) = warm.entries()

    chosen = warm.choose(model=ZEN_PAID)
    assert chosen.id == legacy["id"]
    assert warm.choose(model=_ZEN_FREE) is None
    assert path.read_bytes() == before
    assert warm.entries() == [entry]
    assert warm.current() is None

    _store_zen_rows(path, {**legacy, "model_cooldowns": {"concurrent-model": _RESET + 60, _ZEN_SCOPE: _RESET + 30}})
    assert warm.commit(chosen.id, model=ZEN_PAID).request_count == 1
    after = _stored_zen_rows(path)[chosen.id]
    assert after["last_status"] == "ok"
    assert after["model_cooldowns"] == {"concurrent-model": _RESET + 60, _ZEN_SCOPE: _RESET + 30}
    assert warm.choose(model="concurrent-model") is None


def test_zen_legacy_migration_does_not_hide_a_later_observation(zen_legacy_store):
    from agent.credential_pool import load_pool
    from hermes_cli.auth import write_credential_pool

    path, legacy = zen_legacy_store
    _store_zen_rows(path, legacy)
    warm = load_pool("opencode-zen")
    assert warm.select(model=ZEN_PAID) is not None

    # A peer can finish persisting a failure it observed between the original
    # free refusal and the migration. That is not a replay of the legacy row.
    newer = {**legacy, "last_status_at": _NOW - 1, "last_error_code": 401,
             "last_error_reason": "auth", "last_error_message": "independent refusal"}
    write_credential_pool("opencode-zen", [newer])

    saved = _stored_zen_rows(path)[legacy["id"]]
    assert saved["last_error_code"] == 401
    assert saved["model_cooldowns"][_ZEN_SCOPE] == _RESET
    assert warm.choose(model=ZEN_PAID) is None
    assert warm.select(model=ZEN_PAID) is None
