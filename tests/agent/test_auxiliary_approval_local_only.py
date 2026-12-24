"""Smart approval's auxiliary call is local-only: one attempt on its configured route.

The approval guardian gates every flagged shell command. A timeout there used to retry on
the same provider, walk ``auxiliary.approval.fallback_chain``, and finally fall back to the
main agent model (paid), while the tool call had already timed out. These tests pin the
policy for ``task="approval"``:

  * exactly ONE physical attempt on the configured route, bounded by its own timeout;
  * no same-provider retry, no configured chain, no main-agent-model last resort, no
    auto-detection/discovery lane;
  * a failing local endpoint escalates (the normal explicit ask/deny path) with no cost
    rows recorded and no other provider contacted;
  * a profile without an ``auxiliary.approval`` route does not borrow the main provider;
  * every other auxiliary task keeps today's retry/fallback behavior.
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from agent import auxiliary_client as aux
from agent import aux_accounting
from approval.smart import _smart_approve
import hermes_cli.config as hc
from tests.waiting import async_wait_until, wait_until

# Stated scheduling tolerance for deadline assertions: a 1.0 s budget must return by 1.0 s
# plus this margin on a loaded test runner.
_BUDGET_TOLERANCE = 0.5

LOCAL = "http://127.0.0.1:18080/v1"
FALLBACK = "http://127.0.0.1:18081/v1"
MAIN = "http://127.0.0.1:18082/v1"


@pytest.fixture(autouse=True)
def _clean_aux_state(monkeypatch):
    """No cached clients, config or quarantine entries leak between tests.

    Client construction is replaced with a lightweight stub: ``_openai_http_client_kwargs``
    imports ``agent.process_bootstrap``, which probes the real ``~/.hermes/manifest.json``
    (refused by ``tests/home_io_guard``). No test here sends a real HTTP request.
    """
    aux._client_cache.clear()
    aux._aux_unhealthy_until.clear()
    aux._aux_unhealthy_logged_at.clear()
    hc._LOAD_CONFIG_CACHE.clear()
    monkeypatch.setattr(
        aux, "_create_openai_client",
        lambda *, api_key, base_url, **kwargs: SimpleNamespace(base_url=base_url, api_key=api_key),
    )
    yield
    aux._client_cache.clear()
    aux._aux_unhealthy_until.clear()
    aux._aux_unhealthy_logged_at.clear()
    hc._LOAD_CONFIG_CACHE.clear()


def _write_config(tmp_path, monkeypatch, body: str):
    home = tmp_path / "hermes"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(body)
    monkeypatch.setenv("HERMES_HOME", str(home))
    hc._LOAD_CONFIG_CACHE.clear()
    return home


def _ok_response(text: str = "APPROVE", model: str = "fallback-model"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        model=model,
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=2, total_tokens=14),
    )


class _AttemptRecorder:
    """Stands in for ``_create_with_progress``: counts attempts, never touches a socket.

    The approval route's endpoint always times out; any OTHER endpoint answers like a
    reachable provider (so a forbidden fallback would visibly succeed and bill).
    """

    def __init__(self, *, failing_base_urls=(LOCAL,)):
        self.failing_base_urls = failing_base_urls
        self.attempts: list[dict] = []

    def __call__(self, client, kwargs, task=None, **kw):
        base_url = str(getattr(client, "base_url", "") or "")
        self.attempts.append({"base_url": base_url, "task": task, "timeout": kwargs.get("timeout")})
        if any(base_url.rstrip("/") == failed.rstrip("/") for failed in self.failing_base_urls):
            raise TimeoutError("Request timed out")
        return _ok_response()


def _accounting_rows(monkeypatch):
    rows: list[tuple] = []

    class _FakeSessionDB:
        def record_auxiliary_usage(self, *args, **kwargs):
            rows.append((args, kwargs))

    token = aux_accounting.set_accounting_context(_FakeSessionDB(), "approval-local-only-session")
    # Keep any (pre-fix) transient-retry backoff from adding wall time to the test.
    monkeypatch.setattr(aux, "_TRANSIENT_RETRY_BACKOFF_BASE", 0.0)
    return rows, token


def test_approval_timeout_is_one_attempt_on_its_own_route_and_escalates(tmp_path, monkeypatch):
    """Unreachable/unresponsive local approval endpoint: ONE attempt, no fallback, escalate."""
    _write_config(
        tmp_path, monkeypatch,
        f"""
auxiliary:
  transient_retries: 2
  approval:
    provider: custom
    base_url: {LOCAL}
    model: qwen4-approval
    timeout: 2.0
    fallback_chain:
      - provider: custom
        base_url: {FALLBACK}
        model: paid-fallback-model
model:
  provider: custom
  default: main-agent-model
  base_url: {MAIN}
""",
    )
    recorder = _AttemptRecorder()
    monkeypatch.setattr(aux, "_create_with_progress", recorder)
    rows, token = _accounting_rows(monkeypatch)
    try:
        verdict = _smart_approve("rm -rf build/", "recursive delete")
    finally:
        aux_accounting.reset_accounting_context(token)

    assert verdict == "escalate"
    assert len(recorder.attempts) == 1, recorder.attempts
    assert recorder.attempts[0]["base_url"].rstrip("/") == LOCAL
    assert 0 < recorder.attempts[0]["timeout"] <= 2.0  # bounded by the remaining total budget
    assert rows == [], f"no provider response means no cost rows, got {rows}"


def test_approval_without_configured_route_does_not_borrow_the_main_provider(tmp_path, monkeypatch):
    """A profile with no auxiliary.approval block must not auto-resolve the main model."""
    _write_config(
        tmp_path, monkeypatch,
        f"""
auxiliary: {{}}
model:
  provider: custom
  default: main-agent-model
  base_url: {MAIN}
""",
    )
    resolved: list[tuple] = []
    real_resolve = aux.resolve_provider_client

    def spy_resolve(provider, *args, **kwargs):
        resolved.append((provider, kwargs.get("explicit_base_url")))
        return real_resolve(provider, *args, **kwargs)

    monkeypatch.setattr(aux, "resolve_provider_client", spy_resolve)
    recorder = _AttemptRecorder()
    monkeypatch.setattr(aux, "_create_with_progress", recorder)
    rows, token = _accounting_rows(monkeypatch)
    try:
        verdict = _smart_approve("rm -rf build/", "recursive delete")
    finally:
        aux_accounting.reset_accounting_context(token)

    assert verdict == "escalate"
    assert resolved == [], f"approval must not resolve any provider route: {resolved}"
    assert recorder.attempts == [], recorder.attempts
    assert rows == []


def test_non_approval_task_keeps_same_provider_retry_and_fallback(tmp_path, monkeypatch):
    """Guard against over-broad change: title_generation still falls back as before."""
    _write_config(
        tmp_path, monkeypatch,
        f"""
auxiliary:
  transient_retries: 0
  title_generation:
    provider: custom
    base_url: {LOCAL}
    model: primary-title-model
    timeout: 5
    fallback_chain:
      - provider: custom
        base_url: {FALLBACK}
        model: fallback-title-model
""",
    )
    recorder = _AttemptRecorder(failing_base_urls=(LOCAL,))
    monkeypatch.setattr(aux, "_create_with_progress", recorder)
    rows, token = _accounting_rows(monkeypatch)
    try:
        response = aux.call_llm(
            task="title_generation", messages=[{"role": "user", "content": "make a title"}],
        )
    finally:
        aux_accounting.reset_accounting_context(token)

    assert response.choices[0].message.content == "APPROVE"
    assert [a["base_url"].rstrip("/") for a in recorder.attempts] == [LOCAL, FALLBACK]
    assert recorder.attempts[1]["task"] == "title_generation"
    assert len(rows) >= 1  # the fallback's response is still accounted as before


_MESSAGES = [{"role": "user", "content": "assess this command"}]


class _TransportClient:
    """SDK/transport-boundary fake: counts physical sends without touching a socket."""

    def __init__(self, *, base_url, api_key, async_mode=False, behavior="ok",
                 response_text="APPROVE", model="qwen4-approval", stop_wait=3.0,
                 close_gate=None):
        self.base_url = base_url
        self.api_key = api_key
        self.max_retries = 0
        self._client = SimpleNamespace(follow_redirects=False)
        self.behavior = behavior
        self.response_text = response_text
        self.model = model
        self.stop_wait = stop_wait
        self.close_gate = close_gate
        self.sends: list[dict] = []
        self.closed = False
        self.closed_event = threading.Event()
        self.started = threading.Event()
        self.release = threading.Event()
        self.owner_thread = threading.current_thread().ident
        try:
            self.owner_loop = asyncio.get_running_loop()
        except RuntimeError:
            self.owner_loop = None
        self.close_thread = None
        self.close_loop = None
        if async_mode:
            async def create(**kwargs):
                return await asyncio.to_thread(self._handle, **kwargs)

            async def close():
                self.close_thread = threading.current_thread().ident
                self.close_loop = asyncio.get_running_loop()
                if self.close_gate is not None:
                    await asyncio.to_thread(self._close)
                else:
                    self._close()
        else:
            def create(**kwargs):
                return self._handle(**kwargs)

            def close():
                self.close_thread = threading.current_thread().ident
                self.close_loop = None
                self._close()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
        self.close = close

    def _close(self):
        if self.close_gate is not None:
            self.close_gate.wait(5.0)
        self.closed = True
        self.closed_event.set()

    def _handle(self, **kwargs):
        self.sends.append(dict(kwargs))
        self.started.set()
        if self.behavior == "error":
            raise RuntimeError("401 invalid api key")
        if self.behavior == "negotiation_error":
            raise RuntimeError("streaming negotiation rejected")
        if self.behavior == "stall":
            self.closed_event.wait(self.stop_wait)
            raise TimeoutError("stalled socket closed")
        if self.behavior in {"slow_drip", "late_approve"}:
            self.closed_event.wait(self.stop_wait)
            return _ok_response(self.response_text, model=self.model)
        if self.behavior == "wait_release":
            self.release.wait(self.stop_wait)
            return _ok_response(self.response_text, model=self.model)
        return _ok_response(self.response_text, model=self.model)


def _install_spies(monkeypatch, **behavior):
    created: list[_TransportClient] = []
    counts = {"resolve": 0, "cached": 0}
    real_resolve = aux.resolve_provider_client
    real_cached = aux._get_cached_client

    def factory(*, api_key, base_url, async_mode=False, **kwargs):
        http_client = kwargs.get("http_client")
        if http_client is not None and not async_mode:
            try:
                http_client.close()
            except Exception:
                pass
        client = _TransportClient(
            base_url=base_url, api_key=api_key, async_mode=async_mode, **behavior)
        created.append(client)
        return client

    def resolve_spy(*args, **kwargs):
        counts["resolve"] += 1
        return real_resolve(*args, **kwargs)

    def cached_spy(*args, **kwargs):
        counts["cached"] += 1
        return real_cached(*args, **kwargs)

    monkeypatch.setattr(aux, "_create_openai_client", factory)
    monkeypatch.setattr(aux, "resolve_provider_client", resolve_spy)
    monkeypatch.setattr(aux, "_get_cached_client", cached_spy)
    return created, counts


def _valid_approval_config(timeout: str = "2.0", extra: str = "") -> str:
    return f"""
auxiliary:
  transient_retries: 3
  approval:
    provider: custom
    base_url: {LOCAL}
    model: qwen4-approval
    timeout: {timeout}
{extra}model:
  provider: custom
  default: main-agent-model
  base_url: {MAIN}
"""


def test_approval_missing_base_url_escalates_with_no_client_or_network(tmp_path, monkeypatch):
    """Main model + API credentials available, but no explicit approval base_url: escalate, 0 attempts."""
    aux._reset_aux_semaphores()
    _write_config(tmp_path, monkeypatch, f"""
auxiliary:
  approval:
    provider: custom
    base_url: ""
    model: qwen4-approval
    timeout: 1.0
model:
  provider: custom
  default: main-agent-model
  base_url: {MAIN}
""")
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "NOUS_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "sk-test-available")
    created, counts = _install_spies(monkeypatch)
    token = aux.set_runtime_main("custom", "main-agent-model", base_url=MAIN, api_key="sk-test-available")
    try:
        verdict = _smart_approve("rm -rf build/", "recursive delete")
    finally:
        aux.reset_runtime_main(token)
    assert verdict == "escalate"
    assert created == [], "approval must not construct any client without an explicit local base_url"
    assert counts == {"resolve": 0, "cached": 0}


@pytest.mark.parametrize("approval_block", [
    "    provider: nous\n    base_url: ''\n    model: qwen4-approval\n    api_key: sk-test\n",
    "    provider: openai-api\n    base_url: ''\n    model: qwen4-approval\n    api_key: sk-test\n",
    "    provider: auto\n    base_url: " + LOCAL + "\n    model: qwen4-approval\n    api_key: sk-test\n",
    "    provider: custom:myrouter\n    base_url: " + LOCAL + "\n    model: qwen4-approval\n    api_key: sk-test\n",
    "    provider: custom\n    base_url: https://api.openai.com/v1\n    model: qwen4-approval\n    api_key: sk-test\n",
    "    provider: custom\n    base_url: http://10.10.21.5:8080/v1\n    model: qwen4-approval\n    api_key: sk-test\n",
    "    provider: custom\n    base_url: " + LOCAL + "\n    model: ''\n    api_key: sk-test\n",
    "    provider: custom\n    base_url: " + LOCAL + "\n    model: auto\n    api_key: sk-test\n",
    "    provider: custom\n    base_url: " + LOCAL + "\n    model: qwen4-approval\n    api_key: sk-test\n"
    "    api_mode: anthropic_messages\n",
], ids=["nous", "openai-api-alias", "auto", "named-alias", "remote-url", "outside-cidr",
        "missing-model", "auto-model", "non-chat-wire"])
def test_approval_rejects_untrusted_routes_before_client_construction(tmp_path, monkeypatch, approval_block):
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "NOUS_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "sk-test-available")
    _write_config(tmp_path, monkeypatch, f"""
auxiliary:
  approval:
{approval_block}    timeout: 1.0
model:
  provider: custom
  default: main-agent-model
  base_url: {MAIN}
""")
    created, counts = _install_spies(monkeypatch)
    verdict = _smart_approve("rm -rf build/", "recursive delete")
    assert verdict == "escalate"
    assert created == []
    assert counts == {"resolve": 0, "cached": 0}


@pytest.mark.parametrize("override", [
    {"provider": "custom"},
    {"model": "override-model"},
    {"base_url": LOCAL},
    {"api_key": "sk-override"},
], ids=["provider", "model", "base_url", "api_key"])
def test_approval_rejects_public_route_overrides(tmp_path, monkeypatch, override):
    _write_config(tmp_path, monkeypatch, _valid_approval_config())
    created, counts = _install_spies(monkeypatch)
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        aux.call_llm(task="approval", messages=_MESSAGES, **override)
    assert created == []
    assert counts == {"resolve": 0, "cached": 0}


def test_async_approval_rejects_missing_route_and_overrides(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, f"""
auxiliary:
  approval:
    provider: custom
    base_url: ""
    model: qwen4-approval
    timeout: 1.0
model:
  provider: custom
  default: main-agent-model
  base_url: {MAIN}
""")
    created, counts = _install_spies(monkeypatch)
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
    assert created == [] and counts == {"resolve": 0, "cached": 0}

    _write_config(tmp_path, monkeypatch, _valid_approval_config())
    hc._LOAD_CONFIG_CACHE.clear()
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        asyncio.run(aux.async_call_llm(task="approval", provider="custom", messages=_MESSAGES))
    assert created == [] and counts == {"resolve": 0, "cached": 0}


def test_async_approval_uses_dedicated_local_client_one_nonstream_send(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config())
    created, counts = _install_spies(monkeypatch)
    response = asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
    assert response.choices[0].message.content == "APPROVE"
    assert len(created) == 1
    assert len(created[0].sends) == 1
    assert created[0].sends[0].get("stream") is not True
    assert created[0].closed
    assert counts == {"resolve": 0, "cached": 0}


def test_get_text_auxiliary_client_shares_local_only_policy(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config())
    created, counts = _install_spies(monkeypatch)
    client, model = aux.get_text_auxiliary_client("approval")
    assert client is not created[0], "approval must not hand out the raw mutable SDK client"
    assert client.base_url == created[0].base_url
    assert model == "qwen4-approval"
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        client.chat.completions.create(model="other-model", messages=_MESSAGES)
    assert created[0].sends == [], "unguarded send escaped the guarded facade"
    response = client.chat.completions.create(model="qwen4-approval", messages=_MESSAGES)
    assert response.choices[0].message.content == "APPROVE"
    assert len(created[0].sends) == 1
    assert counts == {"resolve": 0, "cached": 0}
    client.close()

    _write_config(tmp_path, monkeypatch, f"""
auxiliary:
  approval:
    provider: custom
    base_url: https://api.openai.com/v1
    model: qwen4-approval
    timeout: 1.0
model:
  provider: custom
  default: main-agent-model
  base_url: {MAIN}
""")
    hc._LOAD_CONFIG_CACHE.clear()
    created.clear()
    assert aux.get_text_auxiliary_client("approval") == (None, None)
    assert created == []
    assert counts == {"resolve": 0, "cached": 0}


def test_approval_uses_cidr_local_route_with_dedicated_client(tmp_path, monkeypatch):
    lan = "http://10.10.20.225:8080/v1"
    _write_config(tmp_path, monkeypatch, f"""
auxiliary:
  approval:
    provider: custom
    base_url: {lan}
    model: qwen4-35b-a3b-ud-q4_k_xl
    timeout: 2.0
""")
    created, counts = _install_spies(monkeypatch, model="qwen4-35b-a3b-ud-q4_k_xl")
    verdict = _smart_approve("rm -rf build/", "recursive delete")
    assert verdict == "approve"
    assert len(created) == 1
    assert created[0].base_url.rstrip("/") == lan
    assert len(created[0].sends) == 1
    assert created[0].sends[0]["model"] == "qwen4-35b-a3b-ud-q4_k_xl"
    assert created[0].closed
    assert counts == {"resolve": 0, "cached": 0}


def test_approval_single_nonstream_send_under_progress_and_latency_hooks(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config())
    created, counts = _install_spies(monkeypatch)
    latency: dict[str, int] = {}
    with aux.aux_progress_hook(lambda: None):
        response = aux.call_llm(task="approval", messages=_MESSAGES, latency_info=latency)
    assert response.choices[0].message.content == "APPROVE"
    assert len(created) == 1
    assert len(created[0].sends) == 1
    assert created[0].sends[0].get("stream") is not True
    assert created[0].sends[0]["model"] == "qwen4-approval"
    assert created[0].sends[0]["timeout"] <= 2.0
    assert counts == {"resolve": 0, "cached": 0}


@pytest.mark.parametrize("behavior", ["error", "negotiation_error"], ids=["credential", "negotiation"])
def test_approval_single_attempt_on_credential_or_negotiation_error(tmp_path, monkeypatch, behavior):
    _write_config(tmp_path, monkeypatch, _valid_approval_config())
    created, counts = _install_spies(monkeypatch, behavior=behavior)
    verdict = _smart_approve("rm -rf build/", "recursive delete")
    assert verdict == "escalate"
    assert len(created) == 1
    assert len(created[0].sends) == 1
    assert counts == {"resolve": 0, "cached": 0}


def test_approval_stream_true_is_rejected_before_resolution(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config())
    created, counts = _install_spies(monkeypatch)
    with pytest.raises(aux.AuxiliaryClientUnavailable):
        aux.call_llm(task="approval", messages=_MESSAGES, stream=True)
    assert created == []
    assert counts == {"resolve": 0, "cached": 0}


@pytest.mark.parametrize("behavior", ["stall", "slow_drip"], ids=["stalled", "slow-drip"])
def test_approval_total_deadline_bounds_stalled_and_slow_drip(tmp_path, monkeypatch, behavior):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created, counts = _install_spies(monkeypatch, behavior=behavior, stop_wait=3.0)
    started = time.monotonic()
    verdict = _smart_approve("rm -rf build/", "recursive delete")
    elapsed = time.monotonic() - started
    assert verdict == "escalate"
    assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"guardian exceeded its total budget: {elapsed:.2f}s"
    assert len(created) == 1
    assert len(created[0].sends) == 1
    assert created[0].closed_event.wait(2.0), "abandoned worker never closed its client"
    assert counts == {"resolve": 0, "cached": 0}


def test_approve_arriving_after_deadline_is_discarded(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created, counts = _install_spies(monkeypatch, behavior="late_approve", stop_wait=3.0)
    started = time.monotonic()
    verdict = _smart_approve("rm -rf build/", "recursive delete")
    elapsed = time.monotonic() - started
    assert verdict == "escalate"
    assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"guardian exceeded its total budget: {elapsed:.2f}s"
    assert len(created) == 1
    assert len(created[0].sends) == 1
    assert created[0].closed_event.wait(2.0), "abandoned worker never closed its client"
    assert counts == {"resolve": 0, "cached": 0}


def test_approval_deadline_bounds_semaphore_wait(tmp_path, monkeypatch):
    aux._reset_aux_semaphores()
    _write_config(tmp_path, monkeypatch, f"""
auxiliary:
  approval:
    provider: custom
    base_url: {LOCAL}
    model: qwen4-approval
    timeout: 0.5
    max_concurrency: 1
""")
    created, counts = _install_spies(monkeypatch)
    sem = aux._acquire_sync_aux_semaphore("approval")
    assert sem is not None
    sem.acquire()
    release_event = threading.Event()
    holder: dict[str, str] = {}

    def releaser():
        release_event.wait(1.5)
        sem.release()

    def worker():
        holder["verdict"] = _smart_approve("rm -rf build/", "recursive delete")

    helper = threading.Thread(target=releaser, daemon=True)
    helper.start()
    started = time.monotonic()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=3)
    elapsed = time.monotonic() - started
    release_event.set()
    helper.join(timeout=2)
    try:
        assert not thread.is_alive(), "approval guardian ignored its deadline while waiting for a slot"
        assert holder.get("verdict") == "escalate"
        assert elapsed < 1.2, f"guardian exceeded its total budget waiting for a slot: {elapsed:.2f}s"
        assert created == []
        assert counts == {"resolve": 0, "cached": 0}
    finally:
        if sem is not None:
            try:
                sem.release()
            except ValueError:
                pass


def _blocking_factory(created, started, release, **client_kwargs):
    """SDK factory that blocks construction until the test releases it."""

    def factory(*, api_key, base_url, async_mode=False, **kwargs):
        started.set()
        release.wait(2.0)
        client = _TransportClient(
            base_url=base_url, api_key=api_key, async_mode=async_mode, **client_kwargs)
        created.append(client)
        return client

    return factory


def test_blocked_builder_is_bounded_no_sends_and_worker_cleans_up(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created, started, release = [], threading.Event(), threading.Event()
    monkeypatch.setattr(
        aux, "_create_openai_client", _blocking_factory(created, started, release))
    began = time.monotonic()
    verdict = _smart_approve("rm -rf build/", "recursive delete")
    elapsed = time.monotonic() - began
    try:
        assert verdict == "escalate"
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked builder held the caller {elapsed:.2f}s"
        assert started.is_set()
    finally:
        release.set()
    wait_until(lambda: created and created[0].closed, timeout=3.0, what="abandoned worker closed its client")
    assert created[0].sends == [], "abandoned worker sent a request"


def test_blocked_validation_is_bounded_and_late_reply_discarded(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created, _counts = _install_spies(monkeypatch, behavior="ok")
    entered, release = threading.Event(), threading.Event()

    def blocked_validation(response, *args, **kwargs):
        entered.set()
        release.wait(2.0)
        return response

    monkeypatch.setattr(aux, "_validate_llm_response", blocked_validation)
    began = time.monotonic()
    verdict = _smart_approve("rm -rf build/", "recursive delete")
    elapsed = time.monotonic() - began
    try:
        assert verdict == "escalate"
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked validation held the caller {elapsed:.2f}s"
        assert entered.is_set()
        assert len(created) == 1 and len(created[0].sends) == 1
    finally:
        release.set()
    wait_until(lambda: created[0].closed, timeout=3.0, what="abandoned worker closed its client")


def test_blocked_close_does_not_delay_verdict_and_cleanup_is_observed(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    close_gate = threading.Event()
    created, _counts = _install_spies(monkeypatch, behavior="ok", close_gate=close_gate)
    began = time.monotonic()
    verdict = _smart_approve("rm -rf build/", "recursive delete")
    elapsed = time.monotonic() - began
    try:
        assert verdict == "approve"
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked close held the caller {elapsed:.2f}s"
        assert not created[0].closed
    finally:
        close_gate.set()
    assert created[0].closed_event.wait(2.0), "background close never finished"


def test_async_blocked_builder_is_bounded_no_sends_and_worker_cleans_up(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created, started, release = [], threading.Event(), threading.Event()
    monkeypatch.setattr(
        aux, "_create_openai_client", _blocking_factory(created, started, release))
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
    elapsed = time.monotonic() - began
    try:
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked builder held the caller {elapsed:.2f}s"
        assert started.is_set()
    finally:
        release.set()
    wait_until(lambda: created and created[0].closed, timeout=3.0, what="abandoned worker closed its client")
    assert created[0].sends == [], "abandoned worker sent a request"


@pytest.mark.parametrize("behavior", ["stall", "slow_drip"])
def test_async_stalled_and_dripping_transport_bounded_with_cleanup(tmp_path, monkeypatch, behavior):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created, _counts = _install_spies(monkeypatch, behavior=behavior, stop_wait=3.0)
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
    elapsed = time.monotonic() - began
    assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"async guardian exceeded its budget: {elapsed:.2f}s"
    assert len(created) == 1 and len(created[0].sends) == 1
    assert created[0].closed_event.wait(2.0), "abandoned worker never closed its client"


def test_async_delayed_approve_after_deadline_is_discarded(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created, _counts = _install_spies(monkeypatch, behavior="late_approve", stop_wait=3.0)
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
    elapsed = time.monotonic() - began
    assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"async guardian exceeded its budget: {elapsed:.2f}s"
    assert len(created) == 1 and len(created[0].sends) == 1
    assert created[0].closed_event.wait(2.0), "abandoned worker never closed its client"


def test_async_blocked_close_does_not_delay_verdict_and_cleanup_is_observed(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    close_gate = threading.Event()
    created, _counts = _install_spies(monkeypatch, behavior="ok", close_gate=close_gate)
    began = time.monotonic()
    response = asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
    elapsed = time.monotonic() - began
    try:
        assert response.choices[0].message.content == "APPROVE"
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked close held the caller {elapsed:.2f}s"
        assert not created[0].closed
    finally:
        close_gate.set()
    assert created[0].closed_event.wait(2.0), "background close never finished"


def test_sync_cancellation_mid_setup_abandons_worker_with_zero_sends(tmp_path, monkeypatch):
    from tools import context as tools_context

    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="5.0"))
    created, started, release = [], threading.Event(), threading.Event()
    monkeypatch.setattr(
        aux, "_create_openai_client", _blocking_factory(created, started, release))
    malformed = {"verdict": None, "tid": None}

    def worker():
        malformed["tid"] = threading.current_thread().ident
        malformed["verdict"] = _smart_approve("rm -rf build/", "recursive delete")

    thread = threading.Thread(target=worker, daemon=True)
    began = time.monotonic()
    thread.start()
    try:
        assert started.wait(3.0), "blocked builder never started"
        tools_context.set_interrupt(True, malformed["tid"])
        thread.join(timeout=3.0)
        elapsed = time.monotonic() - began
        assert not thread.is_alive(), "cancelled caller stayed blocked in setup"
        assert elapsed <= 1.0, f"cancellation took {elapsed:.2f}s"
        assert malformed["verdict"] == "escalate"
    finally:
        if malformed["tid"] is not None:
            tools_context.set_interrupt(False, malformed["tid"])
        release.set()
    wait_until(lambda: created and created[0].closed, timeout=3.0, what="abandoned worker closed its client")
    assert created[0].sends == [], "cancelled worker sent a request"


def test_async_cancellation_mid_setup_abandons_worker_with_zero_sends(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="5.0"))
    created, started, release = [], threading.Event(), threading.Event()
    monkeypatch.setattr(
        aux, "_create_openai_client", _blocking_factory(created, started, release))

    async def scenario():
        task = asyncio.create_task(aux.async_call_llm(task="approval", messages=_MESSAGES))
        await async_wait_until(started.is_set, timeout=2.0, what="blocked builder started")
        began = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return time.monotonic() - began

    try:
        elapsed = asyncio.run(scenario())
        assert elapsed <= 1.0, f"async cancellation took {elapsed:.2f}s"
    finally:
        release.set()
    wait_until(lambda: created and created[0].closed, timeout=3.0, what="abandoned worker closed its client")
    assert created[0].sends == [], "cancelled worker sent a request"


def test_blocked_pre_approval_hook_is_bounded_zero_sends(tmp_path, monkeypatch):
    from approval import context as approval_context
    from approval.smart import _smart_verdict

    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created = []

    def _never(**kw):
        created.append(kw)
        raise AssertionError("client created")

    monkeypatch.setattr(aux, "_create_openai_client", _never)
    entered, release = threading.Event(), threading.Event()

    def hook(kind, **kwargs):
        if kind == "pre_approval_request":
            entered.set()
            release.wait(2.0)

    monkeypatch.setattr(approval_context, "_fire_approval_hook", hook)
    try:
        began = time.monotonic()
        verdict = _smart_verdict("rm -rf build/", "recursive delete", "pat", ["pat"], "sess")
        elapsed = time.monotonic() - began
        assert verdict == "escalate"
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked pre-hook held the caller {elapsed:.2f}s"
        assert entered.is_set()
        assert created == [], "no client may be built before the pre-approval hook completes"
    finally:
        release.set()


def test_blocked_post_approval_hook_is_bounded_and_discards_late_approve(tmp_path, monkeypatch):
    from approval import context as approval_context
    from approval.smart import _smart_verdict

    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created, _counts = _install_spies(monkeypatch, behavior="ok")
    entered, release = threading.Event(), threading.Event()

    def hook(kind, **kwargs):
        if kind == "post_approval_response":
            entered.set()
            release.wait(2.0)

    monkeypatch.setattr(approval_context, "_fire_approval_hook", hook)
    try:
        began = time.monotonic()
        verdict = _smart_verdict("rm -rf build/", "recursive delete", "pat", ["pat"], "sess")
        elapsed = time.monotonic() - began
        assert verdict == "escalate"
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked post-hook held the caller {elapsed:.2f}s"
        assert entered.is_set()
        assert len(created) == 1 and len(created[0].sends) == 1
    finally:
        release.set()
    wait_until(lambda: created[0].closed, timeout=3.0, what="guardian client closed")


def test_async_blocked_validation_is_bounded_and_late_reply_discarded(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="1.0"))
    created, _counts = _install_spies(monkeypatch, behavior="ok")
    entered, release = threading.Event(), threading.Event()

    def blocked_validation(response, *args, **kwargs):
        entered.set()
        release.wait(2.0)
        return response

    monkeypatch.setattr(aux, "_validate_llm_response", blocked_validation)
    began = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
    elapsed = time.monotonic() - began
    try:
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked async validation held the caller {elapsed:.2f}s"
        assert entered.is_set()
        assert len(created) == 1 and len(created[0].sends) == 1
    finally:
        release.set()
    assert created[0].closed_event.wait(2.0), "abandoned worker never closed its client"


def _wait_cleanup_drained():
    from agent import approval_local_route as route_mod

    wait_until(
        lambda: route_mod._approval_cleanup_snapshot()["active"] == 0,
        timeout=4.0, what="approval cleanup slots released")
    wait_until(
        lambda: route_mod._approval_cleanup_snapshot()["tasks"] == 0,
        timeout=4.0, what="approval cleanup tasks drained")
    wait_until(
        lambda: route_mod._approval_cleanup_snapshot()["threads"] == 0,
        timeout=4.0, what="approval cleanup threads drained")


def test_smart_verdict_blocked_config_lookup_bounded_zero_sends(tmp_path, monkeypatch):
    from agent import approval_local_route as route_mod
    from approval.smart import _smart_verdict

    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="5.0"))
    created, _counts = _install_spies(monkeypatch, behavior="ok")
    monkeypatch.setattr(route_mod, "_APPROVAL_HARD_BUDGET_SECONDS", 1.0)
    entered, release = threading.Event(), threading.Event()

    def blocked_config(task):
        entered.set()
        release.wait(3.0)
        return {"timeout": 0.05}

    monkeypatch.setattr(aux, "_get_auxiliary_task_config", blocked_config)
    try:
        began = time.monotonic()
        verdict = _smart_verdict("rm -rf build/", "recursive delete", "pat", ["pat"], "sess")
        elapsed = time.monotonic() - began
        assert verdict == "escalate"
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked config lookup held the caller {elapsed:.2f}s"
        assert entered.is_set()
        assert created == [], "no client may be built while config lookup is blocked"
    finally:
        release.set()
    _wait_cleanup_drained()


def test_smart_verdict_raising_config_lookup_escalates_zero_sends(tmp_path, monkeypatch):
    from approval.smart import _smart_verdict

    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="5.0"))
    created, _counts = _install_spies(monkeypatch, behavior="ok")

    def raising_config(task):
        raise RuntimeError("config backend exploded")

    monkeypatch.setattr(aux, "_get_auxiliary_task_config", raising_config)
    began = time.monotonic()
    verdict = _smart_verdict("rm -rf build/", "recursive delete", "pat", ["pat"], "sess")
    elapsed = time.monotonic() - began
    assert verdict == "escalate"
    assert elapsed <= _BUDGET_TOLERANCE, f"raising config lookup took {elapsed:.2f}s"
    assert created == []
    _wait_cleanup_drained()


@pytest.mark.parametrize("bad_budget", [float("nan"), float("inf"), 0.0, -1.0, "not-a-number"])
def test_smart_verdict_invalid_hard_budget_escalates_zero_sends(tmp_path, monkeypatch, bad_budget):
    from agent import approval_local_route as route_mod
    from approval.smart import _smart_verdict

    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="5.0"))
    created, _counts = _install_spies(monkeypatch, behavior="ok")
    monkeypatch.setattr(route_mod, "_APPROVAL_HARD_BUDGET_SECONDS", bad_budget)
    began = time.monotonic()
    verdict = _smart_verdict("rm -rf build/", "recursive delete", "pat", ["pat"], "sess")
    elapsed = time.monotonic() - began
    assert verdict == "escalate"
    assert elapsed <= _BUDGET_TOLERANCE, f"invalid budget took {elapsed:.2f}s"
    assert created == []
    _wait_cleanup_drained()


@pytest.mark.parametrize("bad_timeout", [".nan", ".inf", "0", "-1.0"])
def test_smart_approve_invalid_configured_timeout_escalates_zero_sends(tmp_path, monkeypatch, bad_timeout):
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout=bad_timeout))
    created, _counts = _install_spies(monkeypatch, behavior="ok")
    began = time.monotonic()
    verdict = _smart_approve("rm -rf build/", "recursive delete")
    elapsed = time.monotonic() - began
    assert verdict == "escalate"
    assert elapsed <= _BUDGET_TOLERANCE, f"invalid configured timeout took {elapsed:.2f}s"
    assert created == []
    _wait_cleanup_drained()


def test_smart_verdict_interrupt_with_nested_runner_blocks_late_send(tmp_path, monkeypatch):
    from agent import approval_local_route as route_mod
    from approval import smart as smart_mod
    from approval.smart import _smart_verdict
    from tools import context as tools_context

    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="5.0"))
    created, started, release = [], threading.Event(), threading.Event()
    monkeypatch.setattr(
        aux, "_create_openai_client", _blocking_factory(created, started, release))

    def nested(command, description, *args, **kwargs):
        deadline = args[0] if args else kwargs.get("_deadline")

        def work(fence):
            return aux.call_llm(task="approval", messages=_MESSAGES, timeout=5.0, _deadline=deadline)

        return route_mod.run_isolated_approval_sync("approval", deadline, work)

    monkeypatch.setattr(smart_mod, "_smart_approve", nested)
    result = {"tid": None, "verdict": None}

    def worker():
        result["tid"] = threading.current_thread().ident
        result["verdict"] = _smart_verdict("rm -rf build/", "recursive delete", "pat", ["pat"], "sess")

    thread = threading.Thread(target=worker, daemon=True)
    began = time.monotonic()
    thread.start()
    try:
        assert started.wait(3.0), "blocked nested builder never started"
        tools_context.set_interrupt(True, result["tid"])
        thread.join(timeout=3.0)
        elapsed = time.monotonic() - began
        assert not thread.is_alive(), "interrupted verdict caller stayed blocked"
        assert elapsed <= 1.0, f"nested-runner interrupt took {elapsed:.2f}s"
        assert result["verdict"] == "escalate"
    finally:
        if result["tid"] is not None:
            tools_context.set_interrupt(False, result["tid"])
        release.set()
    wait_until(lambda: created and created[0].closed, timeout=3.0, what="nested worker closed its client")
    assert created[0].sends == [], "nested runner sent after the outer operation was interrupted"
    _wait_cleanup_drained()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_permanently_blocked_close_is_bounded_and_drains_after_release(tmp_path, monkeypatch, mode):
    from agent import approval_local_route as route_mod

    _wait_cleanup_drained()
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="2.0"))
    close_gate = threading.Event()
    created, _counts = _install_spies(monkeypatch, behavior="ok", close_gate=close_gate)
    began = time.monotonic()
    if mode == "sync":
        verdict = _smart_approve("rm -rf build/", "recursive delete")
        assert verdict == "approve"
    else:
        response = asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
        assert response.choices[0].message.content == "APPROVE"
    elapsed = time.monotonic() - began
    try:
        assert elapsed <= 1.0 + _BUDGET_TOLERANCE, f"blocked close held the caller {elapsed:.2f}s"
        assert len(created) == 1 and not created[0].closed
        snapshot = route_mod._approval_cleanup_snapshot()
        assert snapshot["active"] == 1, snapshot
        assert snapshot["threads"] + snapshot["tasks"] == 1, snapshot
    finally:
        close_gate.set()
    wait_until(lambda: created[0].closed, timeout=3.0, what="released close completed")
    _wait_cleanup_drained()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_cleanup_capacity_reached_fails_closed_zero_sends(tmp_path, monkeypatch, mode):
    from agent import approval_local_route as route_mod

    _wait_cleanup_drained()
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="2.0"))
    monkeypatch.setattr(route_mod, "_APPROVAL_CLEANUP_LIMIT", 1)
    close_gate = threading.Event()
    created, _counts = _install_spies(monkeypatch, behavior="ok", close_gate=close_gate)
    if mode == "sync":
        assert _smart_approve("rm -rf build/", "recursive delete") == "approve"
    else:
        response = asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
        assert response.choices[0].message.content == "APPROVE"
    assert created[0].closed_event.wait(0.1) is False, "close unexpectedly completed while gated"
    assert route_mod._approval_cleanup_snapshot()["active"] == 1
    second_created, _ = _install_spies(monkeypatch, behavior="ok")
    try:
        if mode == "sync":
            assert _smart_approve("rm -rf build/", "recursive delete") == "escalate"
        else:
            with pytest.raises(aux.AuxiliaryClientUnavailable):
                asyncio.run(aux.async_call_llm(task="approval", messages=_MESSAGES))
        assert second_created == [], "a new client was built at cleanup capacity"
        assert len(created[0].sends) == 1
    finally:
        close_gate.set()
    wait_until(lambda: created[0].closed, timeout=3.0, what="released close completed")
    _wait_cleanup_drained()


def test_async_close_runs_on_owning_loop_after_abandonment(tmp_path, monkeypatch):
    _wait_cleanup_drained()
    _write_config(tmp_path, monkeypatch, _valid_approval_config(timeout="5.0"))
    created, started, release = [], threading.Event(), threading.Event()
    monkeypatch.setattr(
        aux, "_create_openai_client", _blocking_factory(created, started, release))

    async def scenario():
        task = asyncio.create_task(aux.async_call_llm(task="approval", messages=_MESSAGES))
        await async_wait_until(started.is_set, timeout=2.0, what="blocked builder started")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    try:
        asyncio.run(scenario())
    finally:
        release.set()
    wait_until(lambda: created and created[0].closed, timeout=3.0, what="abandoned worker closed its client")
    client = created[0]
    assert client.owner_loop is not None
    assert client.close_loop is client.owner_loop, "async close ran on another loop"
    assert client.close_thread == client.owner_thread, "async close ran on another thread"
    assert client.sends == []
    _wait_cleanup_drained()
