"""GPT-Live account selection with a real, isolated Codex pool and a stubbed call endpoint."""

import io
import json
import time
import urllib.error
from email.message import Message

import pytest

from agent.credential_pool import load_pool
from hermes_cli.auth import read_credential_pool, write_credential_pool
from speech.voice import live


def _login(name, **changes):
    return {"id": name, "source": "manual:device_code", "auth_type": "oauth",
            "access_token": f"fixture-{name}", **changes}


@pytest.fixture
def calls(monkeypatch):
    write_credential_pool("openai-codex", [_login("a"), _login("b", priority=1)])
    monkeypatch.setattr(live, "_live_section", lambda *_: {"auth": "subscription", "api_key": "fixture-paid"})
    seen = []

    class Answer(io.BytesIO):
        headers = {"Location": "/v1/live/rtc_test"}

    def vendor(req, timeout):
        assert req.full_url.startswith("https://chatgpt.com/backend-api/codex/realtime/calls?")
        name = req.get_header("Authorization").removeprefix("Bearer fixture-")
        seen.append(name)
        if name == "a":
            body = {"voice_limit_message": {"description_markdown": "Voice is unavailable until usage resets in 15 minutes."}}
            headers = Message()
            raise urllib.error.HTTPError(req.full_url, 429, "quota", headers, io.BytesIO(json.dumps(body).encode()))
        return Answer(b"v=0\r\nanswer")

    monkeypatch.setattr(live, "open_credentialed_url", vendor)
    return seen


def test_spent_voice_allowance_skips_only_that_login_for_voice_until_reset(calls, monkeypatch):
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    assert live.create_webrtc_session("offer")["session"]["id"] == "rtc_test"
    assert calls == ["a", "b"]
    pool = load_pool("openai-codex")
    text = pool.peek(model="text")
    assert text and text.id == "a" and pool.peek() == text
    now += 899
    live.create_webrtc_session("offer")
    assert calls == ["a", "b", "b"]
    now += 2
    live.create_webrtc_session("offer")
    assert calls == ["a", "b", "b", "a", "b"]


def test_spent_codex_login_is_not_a_sign_out_or_permission_to_bill_a_key(calls, monkeypatch):
    from hermes_cli import auth, auth_codex

    blocked = _login("a", last_status="exhausted", last_error_code=429, last_status_at=time.time(),
                     last_error_reason="usage_limit_reached", last_error_reset_at=time.time() + 3600)
    auth_codex._save_codex_tokens({"access_token": "fixture-a", "refresh_token": "fixture-refresh"})
    blocked.update(source="device_code", refresh_token="fixture-refresh")
    write_credential_pool("openai-codex", [blocked, _login("b", priority=1)])
    monkeypatch.setitem(auth._codex_quota_probe_cache, auth_codex._codex_quota_probe_cache_key("fixture-a"),
                        (time.monotonic(), False))
    live.create_webrtc_session("offer")
    assert calls == ["b"]
    write_credential_pool("openai-codex", [blocked], removed_ids=["b"])
    with pytest.raises(RuntimeError, match="quota") as error:
        live.create_webrtc_session("offer")
    assert not isinstance(error.value, live.MissingLiveCredential) and calls == ["b"]


def test_status_and_start_distinguish_all_voice_allowances_spent_from_missing_login(calls, monkeypatch):
    write_credential_pool("openai-codex", [_login("a"), _login("gateway", auth_type="api_key", priority=1),
                                          _login("remote", base_url="https://other.invalid", priority=2)], removed_ids=["b"])
    with pytest.raises(RuntimeError, match="voice allowance"):
        live.create_webrtc_session("offer")
    before = read_credential_pool("openai-codex")
    status = live.gpt_live_status({})
    assert not status["available"] and "quota" in status["reason"]
    assert status["credentials"]["subscription"]  # connected, but not ready to call
    assert "fixture-" not in json.dumps(status)
    assert read_credential_pool("openai-codex") == before
    with pytest.raises(RuntimeError, match="quota"):
        live.create_webrtc_session("offer")
    assert calls == ["a"]
    monkeypatch.setattr(live, "_live_section", lambda *_: {"auth": "api_key", "api_key": "fixture-paid"})
    pinned = live.gpt_live_status({})
    assert pinned["available"] and pinned["credentials"]["subscription"] and not pinned["reason"]


@pytest.mark.parametrize("code", [403, 429])
def test_other_refusals_do_not_switch_or_cool_an_account(calls, monkeypatch, code):
    def refused(req, timeout):
        calls.append(req.get_header("Authorization"))
        raise urllib.error.HTTPError(req.full_url, code, "busy", Message(), io.BytesIO(b"busy"))

    monkeypatch.setattr(live, "open_credentialed_url", refused)
    with pytest.raises(RuntimeError, match="busy"):
        live.create_webrtc_session("offer")
    assert calls == ["Bearer fixture-a"]
    assert not any(row.get("model_cooldowns") for row in read_credential_pool("openai-codex"))


def test_auto_exhausts_sign_ins_before_falling_back_and_reports_the_change(calls, monkeypatch):
    monkeypatch.setattr(live, "_live_section", lambda *_: {"auth": "auto", "api_key": "fixture-paid"})

    def vendor(req, timeout):
        calls.append(req.get_header("Authorization").removeprefix("Bearer fixture-"))
        if "api.openai.com" in req.full_url:
            return io.BytesIO(b'{"session":{"id":"api"}}')
        body = {"voice_limit_message": {"description_markdown": "Voice unavailable."}}
        headers = Message()
        headers["Retry-After"] = "900"
        raise urllib.error.HTTPError(req.full_url, 429, "quota", headers, io.BytesIO(json.dumps(body).encode()))

    monkeypatch.setattr(live, "open_credentialed_url", vendor)
    for _ in range(2):
        result = live.create_webrtc_session("offer")
        assert result["auth_fallback"]["reason"] == "quota"
        assert result["auth_fallback"]["to"] == "api_key"
    assert calls == ["a", "b", "paid", "paid"]


def test_a_slow_quota_refusal_does_not_restart_the_call_budget(calls, monkeypatch):
    started = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: started)
    vendor = live.open_credentialed_url

    def slow(req, timeout):
        nonlocal started
        started += timeout - 1
        return vendor(req, timeout=timeout)

    monkeypatch.setattr(live, "open_credentialed_url", slow)
    with pytest.raises(RuntimeError, match="voice allowance"):
        live.create_webrtc_session("offer")
    assert calls == ["a"]


def test_eligibility_counts_the_whole_pool_but_never_uses_a_key_for_voice(calls):
    # The short single-login TTL has passed, but this mixed pool still has two rows.
    cooling = _login("a", last_status="exhausted", last_error_code=429, last_status_at=time.time() - 120)
    write_credential_pool("openai-codex", [cooling, _login("b", auth_type="api_key", priority=1)])
    status = live.gpt_live_status({})
    assert not status["available"] and "quota" in status["reason"]
    assert calls == []


def test_refresh_failure_on_second_login_keeps_the_voice_refusal(calls, monkeypatch):
    import httpx

    from agent import credential_pool_bound_refresh

    refresh = credential_pool_bound_refresh.refresh_bound_entry

    def unavailable(pool, row):
        if row == "b":
            raise httpx.ConnectError("login service unavailable")
        return refresh(pool, row)

    monkeypatch.setattr(credential_pool_bound_refresh, "refresh_bound_entry", unavailable)
    with pytest.raises(RuntimeError, match="voice allowance"):
        live.create_webrtc_session("offer")
    assert calls == ["a"]
