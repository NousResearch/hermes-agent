"""Golden wire snapshot: the exact request every registered provider is sent.

Each cell builds one request through the production assembly path
(``agent.turn_api_request.build_api_request``: cache decoration, sanitization, transport
kwargs, Codex preflight, request middleware) for one provider x three reasoning settings,
and compares it against ``tests/fixtures/provider_wire_snapshot.json``.

A change to shared request code that alters what ANY provider receives fails here, naming
the provider and the first diverging key, before a user on that provider finds out. A new
provider fails ``test_snapshot_covers_every_provider`` until its wire is reviewed and recorded.

Intentional wire changes: regenerate and review the JSON diff in the same PR::

    HERMES_UPDATE_WIRE_SNAPSHOT=1 .venv/bin/python -m pytest tests/agent/transports/test_provider_wire_snapshot.py

Regeneration is a read-merge-write of one JSON file per cell and rewrites the file with only the
cells that still exist.
"""

from __future__ import annotations

import json
import os
import re
import socket
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

SNAPSHOT = Path(__file__).resolve().parents[2] / "fixtures" / "provider_wire_snapshot.json"
UPDATE = os.environ.get("HERMES_UPDATE_WIRE_SNAPSHOT") == "1"

REASONING = {
    "unset": None,
    "high": {"enabled": True, "effort": "high"},
    "off": {"enabled": False},
}

TOOLS = [{"type": "function", "function": {
    "name": "terminal", "description": "Run a shell command.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]

# One completed tool round, then a fresh user turn: role mapping, tool-call/result pairing
# and every cache breakpoint slot.
MESSAGES = [
    {"role": "system", "content": "You are a test agent."},
    {"role": "user", "content": "list files"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
        "name": "terminal", "arguments": "{\"command\": \"ls\"}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "a.txt\nb.txt"},
    {"role": "user", "content": "thanks, now summarize"},
]

# A representative model per provider (else the profile's first curated model).
MODELS = {
    "nous": "anthropic/claude-opus-5.5", "openai-codex": "gpt-5.5", "openai-api": "gpt-5.5",
    "xai-oauth": "grok-4", "qwen-oauth": "qwen3-coder-plus", "lmstudio": "qwen/qwen3-8b",
    "gemini": "gemini-3-pro", "kimi-coding": "kimi-k3", "kimi-coding-cn": "kimi-k2.5",
    "stepfun": "step-3", "arcee": "trinity-large", "actual": "actual-1", "minimax": "MiniMax-M3",
    "minimax-oauth": "MiniMax-M3", "minimax-cn": "MiniMax-M3", "anthropic": "claude-opus-5.5",
    "alibaba": "qwen3.5-plus", "alibaba-coding-plan": "qwen3-coder-plus", "xai": "grok-4",
    "ai-gateway": "anthropic/claude-opus-5.5", "opencode-zen": "claude-opus-5.5", "opencode-go": "kimi-k2.5",
    "kilocode": "anthropic/claude-opus-5.5", "xiaomi": "mimo-v2-pro", "tencent-tokenhub": "hunyuan-t1",
    "tencent-tokenplan": "hunyuan-t1", "ollama-cloud": "gpt-oss:120b",
    "bedrock": "us.anthropic.claude-opus-5-5-v1:0", "vertex": "gemini-3-pro", "azure-foundry": "gpt-5.5",
    "alibaba-cn": "qwen3.5-plus", "alibaba-token-plan": "qwen3.5-plus", "alibaba-token-plan-cn": "qwen3.5-plus",
    "alibaba-coding-plan-cn": "qwen3-coder-plus", "deepinfra": "deepseek-ai/DeepSeek-V4",
    "router": "openai/gpt-5.5", "openrouter": "anthropic/claude-opus-5.5", "custom": "my-local-model",
}
# Providers with a user-configured endpoint, or outside the auth registry.
BASE_URLS = {
    "vertex": "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
    "azure-foundry": "https://example.openai.azure.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "custom": "http://127.0.0.1:8080/v1",
}

# Agents built from a base_url alone (``AIAgent(base_url=..., api_key=...)``: ``run_agent.py``
# main, the batch runner, library callers) carry ``provider=""``. Their request quirks are
# detected from the host, so each host-detected quirk gets one base_url-only cell, plus generic
# and local endpoints. Keys are ``base-url:<label>``; they sit outside the registry coverage check.
BASE_URL_ONLY = {
    "base-url:openrouter": ("anthropic/claude-opus-5.5", "https://openrouter.ai/api/v1"),
    "base-url:ai-gateway": ("anthropic/claude-opus-5.5", "https://ai-gateway.vercel.sh/v1"),
    "base-url:nous": ("anthropic/claude-opus-5.5", "https://inference-api.nousresearch.com/v1"),
    "base-url:kimi": ("kimi-k3", "https://api.moonshot.ai/v1"),
    "base-url:kimi-coding": ("kimi-k3", "https://api.kimi.com/coding/v1"),
    "base-url:tokenhub": ("hunyuan-t1", "https://tokenhub.tencentmaas.com/v1"),
    "base-url:nvidia-nim": ("nvidia/nemotron-3-super", "https://integrate.api.nvidia.com/v1"),
    "base-url:qwen-portal": ("qwen3-coder-plus", "https://portal.qwen.ai/v1"),
    "base-url:lmstudio-port": ("qwen/qwen3-8b", "http://127.0.0.1:1234/v1"),
    "base-url:ollama": ("qwen3:8b", "http://127.0.0.1:11434/v1"),
    "base-url:generic": ("my-model", "https://llm.example.com/v1"),
}

# Values that legitimately differ per run or per release; everything else compares exactly.
_VOLATILE = (
    (re.compile(r"client=hermes-client-v[^\"]*"), "client=hermes-client-v<VERSION>"),
    (re.compile(r'"promptId": "[0-9a-f-]{36}"'), '"promptId": "<UUID>"'),
)


def _cells() -> list[tuple[str, str, str]]:
    from hermes_cli.auth import PROVIDER_REGISTRY
    from providers import get_provider_profile

    seen: set[str] = set()
    cells = []
    for pid, cfg in PROVIDER_REGISTRY.items():
        profile = get_provider_profile(pid)
        name = profile.name if profile else pid
        if name in seen or cfg.auth_type == "external_process":
            continue
        seen.add(name)
        fallback = profile.fallback_models[0] if profile and profile.fallback_models else "test-model"
        cells.append((name, MODELS.get(name, fallback), BASE_URLS.get(name) or cfg.inference_base_url))
    for name in ("openrouter", "custom"):
        if name not in seen:
            cells.append((name, MODELS[name], BASE_URLS[name]))
    return cells


@pytest.fixture
def offline(monkeypatch):
    """No network, no ambient AWS profile and no ambient ``HERMES_*TIMEOUT*`` override.
    Capability probes (Ollama ``/api/show``, LM Studio, catalogs) must take their offline answer,
    or the recorded wire depends on a live server. Name resolution is blocked too: some clients
    connect through paths ``socket.connect`` misses. Timeouts are recorded (request ``timeout``,
    stream socket timeouts), so a developer's ``HERMES_API_TIMEOUT`` must not reach them."""
    real_connect = socket.socket.connect

    def guarded(sock, address, *args, **kwargs):
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise OSError(f"network disabled in wire snapshot: {address}")
        return real_connect(sock, address, *args, **kwargs)

    def no_dns(*_args, **_kwargs):
        raise socket.gaierror("DNS disabled in wire snapshot")

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    for name in [n for n in os.environ if n.startswith("HERMES_") and "TIMEOUT" in n]:
        monkeypatch.delenv(name)


def _scrub(value: Any) -> Any:
    """JSON round-trip with per-run values (_VOLATILE) masked, as the snapshot stores it."""
    text = json.dumps(value, sort_keys=True, default=repr)
    for pattern, replacement in _VOLATILE:
        text = pattern.sub(replacement, text)
    return json.loads(text)


def _agent(provider: str, model: str, base_url: str, **agent_kwargs: Any):
    """An offline AIAgent with fresh per-turn state; *agent_kwargs* go to its constructor."""
    from agent.turn_context import _PER_TURN_RESET_STATE
    from run_agent import AIAgent

    with patch("tools.schemas.get_tool_definitions", return_value=TOOLS), \
         patch("tools.schemas.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(provider=provider, model=model, base_url=base_url, api_key="sk-tes...0000",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, session_id="wire-snapshot",
                        **agent_kwargs)
    for name, value in _PER_TURN_RESET_STATE:
        setattr(agent, name, value)
    return agent


def _request(agent, reasoning: dict[str, Any] | None) -> dict[str, Any]:
    """The request kwargs ``build_api_request`` produces for MESSAGES under *reasoning*."""
    from agent.turn_api_request import build_api_request

    agent.reasoning_config = reasoning
    messages = json.loads(json.dumps(MESSAGES))
    return build_api_request(
        agent, api_messages=messages, _moa_prepared_request=None, tools_for_api=agent.tools,
        system_message=messages[0]["content"], messages=messages,
        original_user_message=messages[-1]["content"], approx_tokens=0, total_chars=0, retry_count=0,
        api_call_count=1, api_request_id="req-1", api_start_time=0.0, effective_task_id="task-1",
        turn_id="turn-1",
    ).api_kwargs


def _wire(provider: str, model: str, base_url: str, *, reasoning_rows: dict[str, Any] = REASONING,
          **agent_kwargs: Any) -> dict[str, Any]:
    agent = _agent(provider, model, base_url, **agent_kwargs)
    out: dict[str, Any] = {"api_mode": agent.api_mode}
    for label, reasoning in reasoning_rows.items():
        out[label] = _scrub(_request(agent, reasoning))
    return out


def _first_divergence(expected: Any, actual: Any, path: str = "") -> str:
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in actual:
                return f"{path}.{key}: missing (expected {json.dumps(expected[key])[:200]})"
            if key not in expected:
                return f"{path}.{key}: unexpected {json.dumps(actual[key])[:200]}"
            if expected[key] != actual[key]:
                return _first_divergence(expected[key], actual[key], f"{path}.{key}")
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for i, (e, a) in enumerate(zip(expected, actual)):
            if e != a:
                return _first_divergence(e, a, f"{path}[{i}]")
    return f"{path}: expected {json.dumps(expected)[:200]} got {json.dumps(actual)[:200]}"


def _load(snapshot: Path = SNAPSHOT) -> dict[str, Any]:
    return json.loads(snapshot.read_text(encoding="utf-8")) if snapshot.exists() else {}


CELLS = _cells()
BASE_URL_CELLS = [(key, model, url) for key, (model, url) in BASE_URL_ONLY.items()]
COMPAT_CELLS = (
    "direct-cap", "azure-cap", "family-cap", "ordinary-cap", "named-hook", "host-hook",
    "profile-default-cap", "profile-explicit-cap", "legacy-gpt5", "legacy-codex", "nonleading-system",
    "profile-prepared", "profile-cache-on", "profile-cache-off", "legacy-openai-cache", "legacy-lookalike",
    "legacy-explicit-cache", "caller-top-cache", "caller-body-cache",
)
CELL_KEYS = frozenset({c[0] for c in CELLS} | set(BASE_URL_ONLY) | {f"compat:{c}" for c in COMPAT_CELLS})


def _check(key: str, actual: dict[str, Any], meta: dict[str, Any], snapshot: Path = SNAPSHOT,
           cell_keys: frozenset[str] = CELL_KEYS) -> None:
    """Compare *actual* with the recorded cell; *meta* (the cell's inputs) is stored beside it, not compared.

    Under HERMES_UPDATE_WIRE_SNAPSHOT the cell is written instead, and entries outside *cell_keys*
    (the snapshot's current cells) are dropped."""
    if UPDATE:
        golden = {k: v for k, v in _load(snapshot).items() if k in cell_keys}
        golden[key] = {**meta, **actual}
        snapshot.write_text(json.dumps(dict(sorted(golden.items())), indent=1, sort_keys=True) + "\n",
                            encoding="utf-8")
        return
    expected = _load(snapshot).get(key)
    assert expected is not None, f"{key} has no recorded wire; regenerate the snapshot (module docstring)"
    expected = {k: v for k, v in expected.items() if k not in meta}
    assert actual == expected, f"{key} wire changed — {_first_divergence(expected, actual)}"


@pytest.mark.parametrize("provider,model,base_url", CELLS, ids=[c[0] for c in CELLS])
def test_provider_wire_matches_snapshot(offline, provider, model, base_url):
    _check(provider, _wire(provider, model, base_url), {"model": model, "base_url": base_url})


@pytest.mark.parametrize("key,model,base_url", BASE_URL_CELLS, ids=[c[0] for c in BASE_URL_CELLS])
def test_base_url_only_wire_matches_snapshot(offline, key, model, base_url):
    _check(key, _wire("", model, base_url), {"model": model, "base_url": base_url})


@pytest.mark.parametrize("case", COMPAT_CELLS)
def test_request_compat_wire_matches_snapshot(offline, monkeypatch, case):
    from agent.transports.chat_completions import ChatCompletionsTransport
    from providers.base import ProviderProfile
    import providers

    class HookProfile(ProviderProfile):
        def max_tokens_param(self, **kwargs):
            return "hook_budget"

    class PreparedProfile(ProviderProfile):
        def prepare_messages(self, messages):
            return [{"role": "system", "content": "prepared"}, *messages]

    model, url, provider = "my-model", "https://llm.example.com/v1", ""
    if case in ("direct-cap", "legacy-openai-cache"):
        url = "https://api.openai.com/v1"
    elif case == "azure-cap":
        url = "https://example.openai.azure.com/openai/v1"
    elif case == "legacy-lookalike":
        url = "https://api.openai.com.attacker.example/v1"
    if case in ("family-cap", "legacy-gpt5", "nonleading-system", "profile-prepared"):
        model = "gpt-5-test"
    elif case == "legacy-codex":
        model = "my-codex-model"
    if case == "named-hook":
        provider = "compat-test"
    agent = _agent(provider, model, url)
    if case == "named-hook":
        hook = HookProfile(name=provider)
        monkeypatch.setattr(providers, "get_provider_profile", lambda name: hook if name == provider else None)
        monkeypatch.setattr(providers, "profile_for_host", lambda base_url: None)
    elif case == "host-hook":
        hook = HookProfile(name="compat-host")
        monkeypatch.setattr(providers, "get_provider_profile", lambda name: None)
        monkeypatch.setattr(providers, "profile_for_host", lambda base_url: hook)
    messages = [{"role": "system", "content": "stable"}, {"role": "user", "content": "hello"}]
    if case in ("nonleading-system", "profile-prepared"):
        messages = [{"role": "user", "content": "hello"}, {"role": "system", "content": "later"}]
    params = {"base_url": url, "provider_name": provider, "max_tokens_param_fn": agent._max_tokens_param,
              "session_id": "compat-snapshot"}
    if (case.endswith("-cap") and case != "profile-default-cap") or case in ("named-hook", "host-hook"):
        params["max_tokens"] = 123
    if case.startswith("profile-"):
        cls = PreparedProfile if case == "profile-prepared" else ProviderProfile
        params["provider_profile"] = cls(name="compat-profile", default_max_tokens=456 if "cap" in case else None,
                                         supports_prompt_cache_key=case == "profile-cache-on")
    if case == "legacy-explicit-cache":
        params["supports_prompt_cache_key"] = True
    if case == "caller-top-cache":
        params["request_overrides"] = {"prompt_cache_key": "x" * 100}
    if case == "caller-body-cache":
        params["extra_body_additions"] = {"prompt_cache_key": "y" * 100}
    actual = _scrub(ChatCompletionsTransport().build_kwargs(model, messages, TOOLS, **params))
    _check(f"compat:{case}", actual, {"case": case})


def test_snapshot_covers_every_provider():
    recorded, current = set(_load()), set(CELL_KEYS)
    assert current <= recorded, f"providers without a recorded wire: {sorted(current - recorded)}"
    assert recorded <= current, f"snapshot entries for providers that no longer exist: {sorted(recorded - current)}"
