"""Zero-mock Hypothesis properties: native server-side compaction gates, thresholds, request shaping, replay and the eval preflight probe."""

# == Group A: native server-side compaction (gates, threshold, wire shaping, checkpoint replay) ==
#
# Replaces tests/agent/test_native_compaction.py and tests/evals/test_native_compaction_preflight.py.
#
# Real objects throughout: ``AIAgent`` instances built through normal init (their compaction config written
# by the production config writer ``apply_live_compaction_settings`` or read from a real ``config.yaml``),
# the real chat->Responses converter, ``ResponsesApiTransport``, the auxiliary ``_CodexCompletionsAdapter``
# and the eval probe's real turn loop.
#
# Stand-ins, each at a process/network boundary:
#   * ``FakeLLMServer``: a loopback HTTP endpoint the auxiliary adapter's real OpenAI client posts to; it
#     records the request body and answers 404, which ends the call before any model work.
#   * Provider replies for the response normalizer are real openai SDK ``Response`` objects validated from
#     wire JSON.
#   * The preflight eval runs unmodified: its own loopback Responses SSE server and counting agent subclass
#     are part of the eval under test, not doubles introduced here.
#
# Properties:
#   A1 Model gate: a non-Codex provider asks for native compaction iff the model names the gpt-5.6 family
#      (case-insensitive); the Codex provider asks iff it is on the official Codex base URL.
#   A2 Route gate: only the api.openai.com host (exact, any scheme/port/path) or the Codex backend flag passes;
#      suffix spoofs, other hosts, empty/None and malformed URLs never do.
#   A3 Threshold resolver: matches the documented clamp (automatic = local trigger minus margin, provider
#      floor 1,024, invalid/bool/float config -> automatic, no trigger -> configured or the documented default).
#   A4 Rejection matcher: matches iff the text names the field AND carries rejection language AND the status is
#      400/unknown/non-numeric; echoes, generic transport errors and non-400 statuses never match.
#   A5 Request gate on real agents: across runtime capability, config mode/enabled/threshold/checkpoint_required,
#      rejection verdict, xAI flag, endpoint quirk and backend flag, the payload is present exactly per the
#      composed gate and carries the documented threshold (Codex midpoint net vs clamped threshold).
#   A6 Loaded config reaches the request: a real config.yaml's native mode and threshold reach
#      ``_build_api_kwargs`` (invalid threshold -> automatic; ineligible model never sends).
#   A7 Pruning around the newest checkpoint run: identity without a usable checkpoint; otherwise
#      [newest run] + [pre-checkpoint users, newest-first within budget, boundary head-truncated] + [post].
#   A8 Multilingual retention budget: the boundary user's kept head is costed by the multilingual estimator
#      (ASCII 4 chars/token, Cyrillic 2, CJK 1), not budget*4 chars.
#   A9 Converter replay: ineligible (and default) requests equal the pre-feature wire; eligible requests lead
#      with the newest same-issuer, non-blank checkpoint run (no internal stamp), keep every user ask and drop
#      only pre-checkpoint assistant turns.
#   A10 Transport + auxiliary adapter: build_kwargs prunes iff context_management is sent; convert_messages and
#      the auxiliary adapter (real HTTP body) never replay a checkpoint nor drop history.
#   A11 Preflight + capture: preflight keeps context_management and non-blank compaction input items, drops
#      blank ones; a provider compaction output item lands in the reasoning sidecar stamped with its issuer.
#   A12 Eval probe: a captured / restored checkpoint is replayed once in full, preflight produces an estimate,
#      local compression does not false-trigger, and real usage above threshold still compresses next turn.

import json
from typing import Any
from urllib.parse import urlsplit

import openai
import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st
from openai.types.responses import Response

from agent.auxiliary_client import _CodexCompletionsAdapter
from agent.codex_responses_adapter import (
    ResponsesEndpointQuirks,
    _chat_messages_to_responses_input,
    _normalize_codex_response,
    _preflight_codex_api_kwargs,
    _preflight_codex_input_items,
)
from agent.compaction.modes.native import (
    DEFAULT_COMPACT_THRESHOLD,
    apply_live_compaction_settings,
    is_direct_openai_route,
    is_native_compaction_model,
    is_native_compaction_rejection,
    native_compaction_context_management,
    prune_pre_checkpoint_items,
    resolve_compact_threshold,
)
from agent.transports.codex import ResponsesApiTransport
from evals.native_compaction import ab_checkpoint_preflight
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer

_a_PURE = settings(max_examples=50, deadline=None)
_a_SLOW_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_a_FIXTURE_OK = [HealthCheck.function_scoped_fixture, HealthCheck.too_slow]
_a_CODEX_URL = "https://chatgpt.com/backend-api/codex"
_a_OPENAI_URL = "https://api.openai.com/v1"
_a_MARGIN = 8_192
_a_FLOOR = 1_024


# -- independent oracles ---------------------------------------------------------------------------------------


def _a_positive(value: Any, *, floats_ok: bool) -> int | None:
    if value is None or isinstance(value, bool) or (isinstance(value, float) and not floats_ok):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _a_expected_threshold(configured: Any, local_trigger: Any) -> int:
    local = _a_positive(local_trigger, floats_ok=True)
    upper = None
    if local is not None:
        upper = max(_a_FLOOR, local - _a_MARGIN if local > _a_MARGIN else int(local * 0.8))
    explicit = _a_positive(configured, floats_ok=False)
    if explicit is None:
        return DEFAULT_COMPACT_THRESHOLD if upper is None else upper
    return explicit if upper is None else max(_a_FLOOR, min(explicit, upper))


def _a_cost(text: str) -> int:
    """The multilingual retention cost for the alphabets these tests generate (ASCII, Cyrillic, CJK)."""
    if text.isascii():
        return max(1, (len(text) + 3) // 4)
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_bytes = len(text.encode("utf-8")) - 3 * cjk
    return max(1, cjk + (other_bytes + 3) // 4)


def _a_text_of(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [] if isinstance(part, dict))


def _a_wire_messages(items: list[dict[str, Any]], role: str) -> list[str]:
    return [_a_text_of(i) for i in items if i.get("role") == role and i.get("type", "message") == "message"]


def _a_wire_checkpoints(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [i for i in items if i.get("type") == "compaction"]


# -- A1 / A2: model and route gates -----------------------------------------------------------------------------

_a_models = st.one_of(
    st.none(),
    st.builds(lambda pre, core, suf: pre + core + suf, st.sampled_from(["", " ", "openai/"]),
              st.sampled_from(["gpt-5.6", "GPT-5.6", "Gpt-5.6"]), st.sampled_from(["", "-mini", "-2026-07-15", " "])),
    st.sampled_from(["gpt-5.1", "gpt-5.2", "gpt-5.3-codex", "gpt-4o", "o3", "", "   ", "gpt-5", "gpt-56"]),
    st.text(alphabet="gpt-5.6o3 ", max_size=9),
)


@_a_PURE
@given(model=_a_models, provider=st.sampled_from([None, "", "openai-api", "openrouter", "openai-codex", " OpenAI-Codex "]),
       base_url=st.sampled_from([None, "", _a_CODEX_URL, _a_CODEX_URL + "/", _a_OPENAI_URL, "https://openrouter.ai/api/v1",
                                 "http://chatgpt.com/backend-api/codex", "https://chatgpt.com.evil.com/backend-api/codex"]))
@example(model="gpt-5.6", provider=None, base_url=None)
@example(model="GPT-5.6-2026-07-15", provider=None, base_url=None)
@example(model="gpt-5.3-codex", provider=None, base_url=None)
def test_a_model_gate_is_the_gpt56_family_or_the_official_codex_route(model, provider, base_url):
    stripped = (model or "").strip()
    if not stripped:
        expected = False
    elif (provider or "").strip().lower() == "openai-codex":
        expected = base_url in (_a_CODEX_URL, _a_CODEX_URL + "/")
    else:
        expected = "gpt-5.6" in stripped.lower()
    assert is_native_compaction_model(model, provider=provider, base_url=base_url) is expected


_a_urls = st.one_of(
    st.sampled_from([None, "", "http://[::1", "not a url", "api.openai.com"]),
    st.builds(lambda scheme, host, port, path: f"{scheme}{host}{port}{path}",
              st.sampled_from(["https://", "http://"]),
              st.sampled_from(["api.openai.com", "API.OpenAI.com", "api.openai.com.evil.com", "evil.api.openai.com",
                               "notapi.openai.com", "openrouter.ai", "api.x.ai",
                               "models.github.ai", "localhost", "evil.com", "chatgpt.com", "openai.com"]),
              st.sampled_from(["", ":443", ":1234"]),
              st.sampled_from(["", "/v1", "/api.openai.com/v1", "/backend-api/codex"])),
)


@_a_PURE
@given(base_url=_a_urls, codex_backend=st.booleans())
@example(base_url="https://api.openai.com.evil.com/v1", codex_backend=False)
@example(base_url=_a_CODEX_URL, codex_backend=True)
@example(base_url="https://evil.api.openai.com/v1", codex_backend=False)
def test_a_route_gate_is_exactly_the_openai_host_or_the_codex_backend(base_url, codex_backend):
    try:
        host = (urlsplit(base_url or "").hostname or "").lower()
    except ValueError:
        host = ""
    expected = codex_backend or host == "api.openai.com"
    assert is_direct_openai_route(base_url, is_codex_backend=codex_backend) is expected


# -- A3: threshold resolver ----------------------------------------------------------------------------------------

_a_configured = st.one_of(st.none(), st.integers(-10, 3_000_000), st.floats(allow_nan=False, allow_infinity=False),
                          st.sampled_from(["garbage", True, False, "200000", "-3", "", 1.5]))
_a_local = st.one_of(st.none(), st.integers(-10, 3_000_000), st.sampled_from([True, False, "garbage", "765000", 8_192, 8_193, 1]))


@_a_PURE
@given(configured=_a_configured, local=_a_local)
@example(configured=200_000, local=100_000)
@example(configured=200_000, local=None)
@example(configured="garbage", local=765_000)
@example(configured=True, local=765_000)
@example(configured=-5, local=765_000)
@example(configured=1.5, local=765_000)
@example(configured=None, local=None)
@example(configured=None, local=8_193)
@example(configured=None, local=8_192)
@example(configured=None, local=1)
@example(configured=200_000, local=4_000)
def test_a_compact_threshold_follows_the_documented_clamp(configured, local):
    got = resolve_compact_threshold(configured, local)
    assert got == _a_expected_threshold(configured, local)
    trigger = _a_positive(local, floats_ok=True)
    if trigger is not None:
        assert _a_FLOOR <= got <= max(_a_FLOOR, trigger)


# -- A4: structured rejection matcher -------------------------------------------------------------------------------

_a_FIELDS = ("context_management", "compact_threshold")
_a_REJECTIONS = ("Unknown parameter:", "invalid value for", "unsupported field", "Unrecognized request argument",
                 "not supported:", "Extra field not permitted:")
_a_NOISE = ("An error occurred while processing your request", "Broken pipe", "Rate limit exceeded",
            "upstream timeout while processing request with", "connection reset; last request included",
            "Error code: 400 -", "")


@_a_PURE
@given(noise=st.sampled_from(_a_NOISE), field=st.one_of(st.none(), st.sampled_from(_a_FIELDS)),
       rejection=st.one_of(st.none(), st.sampled_from(_a_REJECTIONS)), upper=st.booleans(),
       status=st.sampled_from([None, 400, "400", 500, 503, 429, 401, "not-a-number"]))
@example(noise="Error code: 400 -", field="context_management", rejection="Unknown parameter:", upper=False, status=429)
@example(noise="", field="compact_threshold", rejection="unsupported field", upper=False, status="not-a-number")
@example(noise="upstream timeout while processing request with", field="context_management", rejection=None, upper=False,
         status=None)
def test_a_rejection_matches_only_a_structured_400_on_the_field(noise, field, rejection, upper, status):
    parts = [noise] + ([rejection] if rejection else []) + ([f"'{field}'=[{{...}}]"] if field else [])
    text = " ".join(parts)
    text = text.upper() if upper else text
    status_ok = status is None or status == "not-a-number" or int(status) == 400
    expected = field is not None and rejection is not None and status_ok
    assert is_native_compaction_rejection(text, status) is expected
    if status is None:
        assert is_native_compaction_rejection(text) is expected
    assert is_native_compaction_rejection(None, status) is False


# -- A5: request gate on real agents ----------------------------------------------------------------------------

_a_AGENT_SPECS = {
    "direct56": ("gpt-5.6", _a_OPENAI_URL, "openai-api", None),
    "direct51": ("gpt-5.1", _a_OPENAI_URL, "openai-api", None),
    "router56": ("gpt-5.6", "https://openrouter.ai/api/v1", "openrouter", None),
    "proxy56": ("gpt-5.6", "https://trusted-proxy.example/v1", "custom", {"openai_native_compaction": True}),
    "codex56": ("gpt-5.6", _a_CODEX_URL, "openai-codex", None),
    "codex52": ("gpt-5.2", _a_CODEX_URL, "openai-codex", None),
}


def _a_build_agent(model: str, base_url: str, provider: str, capabilities: dict[str, bool] | None = None) -> AIAgent:
    return AIAgent(
        api_key="test-key", base_url=base_url, api_mode="codex_responses", model=model, provider=provider,
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[], capabilities=capabilities,
    )


@pytest.fixture
def a_gate_agents() -> dict[str, tuple[AIAgent, Any]]:
    """Each real agent with the runtime capability map its own init resolved."""
    agents = {name: _a_build_agent(*spec) for name, spec in _a_AGENT_SPECS.items()}
    return {name: (agent, agent.runtime_capabilities) for name, agent in agents.items()}


_a_GATES = ("mode", "enabled", "checkpoint_required", "rejected", "runtime", "xai", "endpoint")


def _a_gate_values(gate: str, codex_route: bool, init_grants: bool) -> tuple[list[Any], list[Any]]:
    """(open values, closed values) for one gate; each list holds several raw spellings of the same verdict."""
    if gate == "mode":
        auto = ["auto", " Auto "]
        return [True, "true", 1] + (auto if codex_route else []), [False, 0, None, "false"] + ([] if codex_route else auto)
    if gate == "enabled":
        return [True, "true", "yes", 1], [False, "false", "no", 0]
    if gate == "runtime":
        resolved = ["resolved"]
        return ["unresolved", "granted"] + (resolved if init_grants else []), ["denied"] + ([] if init_grants else resolved)
    if gate == "endpoint":
        return [None, ResponsesEndpointQuirks()], [ResponsesEndpointQuirks(native_compaction=False)]
    return [False], [True]  # checkpoint_required, rejected, xai


def _a_gate_spec(name: str) -> tuple[bool, bool]:
    model, base_url, provider, _ = _a_AGENT_SPECS[name]
    codex_route = provider == "openai-codex"
    return codex_route, codex_route or ("gpt-5.6" in model and base_url == _a_OPENAI_URL)


def _a_gate_case(name: str, closed: tuple = (), codex_backend: bool = False, threshold_raw: Any = None,
                 trigger_fraction: float = 0.5) -> dict[str, Any]:
    """A pinned case: every gate at its first open spelling except ``closed`` (first closed spelling)."""
    codex_route, init_grants = _a_gate_spec(name)
    raw = {gate: _a_gate_values(gate, codex_route, init_grants)[1 if gate in closed else 0][0] for gate in _a_GATES}
    return {"name": name, "closed": list(closed), "raw": raw, "codex_backend": codex_backend,
            "threshold_raw": threshold_raw, "trigger_fraction": trigger_fraction}


@st.composite
def _a_gate_cases(draw) -> dict[str, Any]:
    name = draw(st.sampled_from(sorted(_a_AGENT_SPECS)))
    closed = draw(st.lists(st.sampled_from(_a_GATES), max_size=2, unique=True))
    codex_route, init_grants = _a_gate_spec(name)
    raw = {gate: draw(st.sampled_from(_a_gate_values(gate, codex_route, init_grants)[1 if gate in closed else 0]))
           for gate in _a_GATES}
    return {"name": name, "closed": closed, "raw": raw, "codex_backend": draw(st.booleans()),
            "threshold_raw": draw(st.one_of(st.none(), st.integers(1, 2_000_000), st.sampled_from(["bad", -5, 1.5, True]))),
            "trigger_fraction": draw(st.floats(0.05, 0.95))}


_a_PINNED_GATE_CASES = [_a_gate_case("direct56", (gate,)) for gate in _a_GATES] + [
    _a_gate_case("direct56", threshold_raw=200_000), _a_gate_case("direct56", codex_backend=True),
    _a_gate_case("proxy56"), _a_gate_case("router56"), _a_gate_case("router56", codex_backend=True),
    _a_gate_case("direct51"), _a_gate_case("codex52", codex_backend=True), _a_gate_case("codex56", codex_backend=True),
]


def _a_with_pinned_gate_cases(test):
    for case in reversed(_a_PINNED_GATE_CASES):
        test = example(case=case)(test)
    return test


@settings(max_examples=30, deadline=None, phases=_a_SLOW_PHASES, suppress_health_check=_a_FIXTURE_OK)
@given(case=_a_gate_cases())
@_a_with_pinned_gate_cases
def test_a_request_gate_on_real_agents_composes_every_gate(a_gate_agents, case):
    name, closed, raw = case["name"], case["closed"], case["raw"]
    threshold_raw, trigger_fraction, codex_backend = case["threshold_raw"], case["trigger_fraction"], case["codex_backend"]
    model, base_url, _provider, caps = _a_AGENT_SPECS[name]
    agent, init_caps = a_gate_agents[name]
    codex_route, init_grants = _a_gate_spec(name)
    assert init_caps == {"native_compaction": init_grants}
    apply_live_compaction_settings(agent, {
        "enabled": raw["enabled"], "codex_responses_native": raw["mode"],
        "codex_responses_compact_threshold": threshold_raw, "checkpoint_required": raw["checkpoint_required"],
    })
    agent._native_compaction_rejected = raw["rejected"]
    agent.runtime_capabilities = {
        "resolved": init_caps, "unresolved": None, "granted": {"native_compaction": True},
        "denied": {"native_compaction": False},
    }[raw["runtime"]]
    cc = agent.context_compressor
    cc.threshold_tokens = max(1, int(cc.context_length * trigger_fraction))

    payload = native_compaction_context_management(agent, is_codex_backend=codex_backend, is_xai_responses=raw["xai"],
                                                   endpoint=raw["endpoint"])

    mode_raw, endpoint = raw["mode"], raw["endpoint"]
    mode = "auto" if isinstance(mode_raw, str) and mode_raw.strip().lower() == "auto" else mode_raw in (True, "true", 1)
    enabled = str(raw["enabled"]).lower() in {"true", "1", "yes"}
    runtime = raw["runtime"]
    capability_ok = runtime in ("unresolved", "granted") or (runtime == "resolved" and init_grants)
    requested = not raw["rejected"] and (mode is True or (mode == "auto" and codex_route))
    model_ok = codex_route or "gpt-5.6" in model
    route_ok = caps is not None or codex_backend or base_url == _a_OPENAI_URL
    endpoint_ok = endpoint is None or endpoint.native_compaction
    sends = (capability_ok and requested and enabled and not raw["checkpoint_required"] and not raw["xai"]
             and endpoint_ok and model_ok and route_ok)
    assert sends is (not closed and model_ok and route_ok)  # the generator really opens/closes each gate
    if not sends:
        assert payload is None
        return
    explicit = _a_positive(threshold_raw, floats_ok=False)
    trigger, window = cc.threshold_tokens, cc.context_length
    if codex_backend and explicit is None and 0 < trigger < window:
        threshold = (trigger + window) // 2
    else:
        threshold = _a_expected_threshold(explicit, trigger)
    assert payload == [{"type": "compaction", "compact_threshold": threshold}]


# -- A6: loaded config reaches the request ----------------------------------------------------------------------


@settings(max_examples=2, deadline=None, phases=_a_SLOW_PHASES, suppress_health_check=_a_FIXTURE_OK)
@given(model=st.sampled_from(["gpt-5.6", "gpt-5.1"]), mode_yaml=st.sampled_from(["true", "false", "auto"]),
       threshold_yaml=st.one_of(st.none(), st.integers(1, 2_000_000).map(str),
                                st.sampled_from(['"bad"', "-5", "1.5", "true", "200000"])))
@example(model="gpt-5.6", mode_yaml="true", threshold_yaml=None)
@example(model="gpt-5.6", mode_yaml="true", threshold_yaml="200000")
@example(model="gpt-5.6", mode_yaml="true", threshold_yaml='"bad"')
@example(model="gpt-5.1", mode_yaml="true", threshold_yaml=None)
def test_a_loaded_config_reaches_the_request_threshold(tmp_path, monkeypatch, model, mode_yaml, threshold_yaml):
    home = tmp_path / f"home-{len(list(tmp_path.iterdir()))}"
    home.mkdir()
    lines = ["compression:", f"  codex_responses_native: {mode_yaml}"]
    if threshold_yaml is not None:
        lines.append(f"  codex_responses_compact_threshold: {threshold_yaml}")
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    agent = _a_build_agent(model, _a_OPENAI_URL, "openai-api")
    agent.context_compressor.threshold_tokens = 765_000
    kwargs = agent._build_api_kwargs([{"role": "user", "content": "hi"}])

    configured = None
    if threshold_yaml is not None and threshold_yaml.lstrip("-").isdigit() and int(threshold_yaml) > 0:
        configured = int(threshold_yaml)
    assert agent.codex_responses_compact_threshold == configured
    if model == "gpt-5.6" and mode_yaml == "true":
        assert kwargs["context_management"] == [
            {"type": "compaction", "compact_threshold": _a_expected_threshold(configured, 765_000)}]
    else:
        assert "context_management" not in kwargs


# -- A7 / A8: pruning around the newest checkpoint run ----------------------------------------------------------

_a_BLOBS = st.sampled_from(["", "  ", "blobA", "blobB", "blobC"])


@st.composite
def _a_wire_items(draw) -> list[dict[str, Any]]:
    kinds = draw(st.lists(st.sampled_from(["user", "assistant", "call", "cp"]), max_size=14))
    items: list[dict[str, Any]] = []
    for at, kind in enumerate(kinds):
        if kind == "user":
            items.append({"role": "user", "content": f"u{at}" + "x" * draw(st.integers(0, 300))})
        elif kind == "assistant":
            items.append({"role": "assistant", "content": f"a{at}"})
        elif kind == "call":
            items += [{"type": "function_call", "call_id": f"c{at}", "name": "t", "arguments": "{}"},
                      {"type": "function_call_output", "call_id": f"c{at}", "output": "out"}]
        else:
            items.append({"type": "compaction", "encrypted_content": draw(_a_BLOBS)})
    return items


def _a_usable(item: dict[str, Any]) -> bool:
    blob = item.get("encrypted_content")
    return item.get("type") == "compaction" and isinstance(blob, str) and bool(blob.strip())


def _a_expected_prune(items: list[dict[str, Any]], budget: int) -> list[dict[str, Any]]:
    usable = [i for i, item in enumerate(items) if _a_usable(item)]
    if not usable:
        return items
    last = first = usable[-1]
    while first > 0 and _a_usable(items[first - 1]):
        first -= 1
    retained: list[dict[str, Any]] = []
    remaining = budget
    for item in reversed(items[:first]):
        if item.get("role") != "user" or "type" in item or remaining <= 0:
            continue
        cost = _a_cost(item["content"])
        if cost <= remaining:
            retained.append(item)
            remaining -= cost
        else:
            retained.append({**item, "content": item["content"][: remaining * 4]})
            remaining = 0
    return items[first:last + 1] + retained[::-1] + items[last + 1:]


@_a_PURE
@given(items=_a_wire_items(), budget=st.one_of(st.none(), st.integers(0, 400)))
@example(items=[{"role": "user", "content": "goal"}, {"role": "assistant", "content": "ack"},
                {"role": "user", "content": "constraint"}, {"type": "compaction", "encrypted_content": "old"},
                {"role": "user", "content": "mid ask"}, {"type": "compaction", "encrypted_content": "newA"},
                {"type": "compaction", "encrypted_content": "newB"}, {"role": "assistant", "content": "post"},
                {"role": "user", "content": "tail ask"}], budget=None)
@example(items=[{"role": "user", "content": "goal"}, {"type": "compaction", "encrypted_content": "b"},
                {"role": "user", "content": "next"}], budget=0)
def test_a_prune_keeps_newest_checkpoint_run_then_budgeted_user_asks_then_tail(items, budget):
    snapshot = json.loads(json.dumps(items))
    out = prune_pre_checkpoint_items(items) if budget is None else prune_pre_checkpoint_items(
        items, retained_user_token_budget=budget)
    assert out == _a_expected_prune(snapshot, 64_000 if budget is None else budget)
    assert items == snapshot


@_a_PURE
@given(char=st.sampled_from(["x", "ж", "中"]), old_len=st.integers(1, 4_000), newer_len=st.integers(1, 2_400),
       budget=st.integers(0, 700))
@example(char="x", old_len=4_000, newer_len=2_000, budget=600)
@example(char="ж", old_len=4_000, newer_len=2_000, budget=600)
@example(char="中", old_len=4_000, newer_len=2_000, budget=600)
def test_a_boundary_ask_is_head_truncated_by_multilingual_cost(char, old_len, newer_len, budget):
    old, newer = char * old_len, "y" * newer_len
    out = prune_pre_checkpoint_items(
        [{"role": "user", "content": old}, {"role": "user", "content": newer},
         {"type": "compaction", "encrypted_content": "b"}], retained_user_token_budget=budget)
    assert out[0] == {"type": "compaction", "encrypted_content": "b"}
    users = _a_wire_messages(out, "user")
    newer_cost = _a_cost(newer)
    if budget <= 0:
        assert users == []
        return
    if newer_cost > budget:
        assert users == ["y" * min(newer_len, budget * 4)]
        return
    remaining = budget - newer_cost
    chars_per_token = {"x": 4, "ж": 2, "中": 1}[char]
    kept = old if _a_cost(old) <= remaining else char * min(old_len, remaining * chars_per_token)
    assert users == ([kept] if kept else []) + [newer]


# -- A9 / A10: converter, transport and auxiliary adapter replay --------------------------------------------------

_a_ISSUERS = st.sampled_from([None, "codex_backend", "xai_responses"])


@st.composite
def _a_histories(draw) -> list[dict[str, Any]]:
    turns = draw(st.integers(1, 5))
    history: list[dict[str, Any]] = []
    for turn in range(turns):
        history.append({"role": "user", "content": f"ask {turn}"})
        reply: dict[str, Any] = {"role": "assistant", "content": f"reply {turn}"}
        items = draw(st.lists(st.tuples(_a_BLOBS, _a_ISSUERS), max_size=2))
        if items:
            reply["codex_reasoning_items"] = [
                {"type": "compaction", "encrypted_content": f"{blob}{turn}" if blob.strip() else blob,
                 **({"_issuer_kind": issuer} if issuer else {})}
                for blob, issuer in items]
        history.append(reply)
    history.append({"role": "user", "content": "next ask"})
    return history


def _a_replayable(history: list[dict[str, Any]], issuers: tuple) -> tuple[int | None, list[str]]:
    """Index and blobs of the newest assistant turn carrying a replayable checkpoint for ``issuers``."""
    found: tuple[int | None, list[str]] = (None, [])
    for at, msg in enumerate(history):
        blobs = [ri["encrypted_content"] for ri in msg.get("codex_reasoning_items", [])
                 if ri["encrypted_content"].strip() and ri.get("_issuer_kind") in issuers]
        if blobs:
            found = (at, blobs)
    return found


def _a_strip_sidecar(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in msg.items() if k != "codex_reasoning_items"} for msg in history]


def _a_assert_pre_feature(items: list[dict[str, Any]], history: list[dict[str, Any]]) -> None:
    assert _a_wire_checkpoints(items) == []
    assert _a_wire_messages(items, "user") == [m["content"] for m in history if m["role"] == "user"]
    assert _a_wire_messages(items, "assistant") == [m["content"] for m in history if m["role"] == "assistant"]


def _a_assert_restructured(items: list[dict[str, Any]], history: list[dict[str, Any]], issuers: tuple) -> None:
    carrier, blobs = _a_replayable(history, issuers)
    if carrier is None:
        _a_assert_pre_feature(items, history)
        return
    assert items[: len(blobs)] == [{"type": "compaction", "encrypted_content": blob} for blob in blobs]
    assert len(_a_wire_checkpoints(items)) == len(blobs)
    assert _a_wire_messages(items, "user") == [m["content"] for m in history if m["role"] == "user"]
    assert _a_wire_messages(items, "assistant") == [
        m["content"] for m in history[carrier:] if m["role"] == "assistant"]


@_a_PURE
@given(history=_a_histories(), issuer=st.sampled_from(["codex_backend", "xai_responses"]), eligible=st.booleans())
def test_a_converter_replays_checkpoints_only_for_an_eligible_request(history, issuer, eligible):
    items = _chat_messages_to_responses_input(history, current_issuer_kind=issuer, native_compaction_eligible=eligible)
    assert all("_issuer_kind" not in item for item in items)
    if eligible:
        _a_assert_restructured(items, history, (None, issuer))
        return
    assert items == _chat_messages_to_responses_input(_a_strip_sidecar(history), current_issuer_kind=issuer)
    assert items == _chat_messages_to_responses_input(history, current_issuer_kind=issuer)
    _a_assert_pre_feature(items, history)
    assert _chat_messages_to_responses_input(history) == _chat_messages_to_responses_input(_a_strip_sidecar(history))


@_a_PURE
@given(history=_a_histories(), threshold=st.integers(1_024, 400_000), send=st.booleans())
def test_a_transport_prunes_exactly_when_context_management_is_sent(history, threshold, send):
    transport = ResponsesApiTransport()
    payload = [{"type": "compaction", "compact_threshold": threshold}] if send else None
    kwargs = transport.build_kwargs(model="gpt-5.6" if send else "gpt-5.2", messages=history, is_codex_backend=True,
                                    context_management=payload)
    if send:
        assert kwargs["context_management"] == payload
        _a_assert_restructured(kwargs["input"], history, (None, "codex_backend"))
    else:
        assert "context_management" not in kwargs
        _a_assert_pre_feature(kwargs["input"], history)
    _a_assert_pre_feature(transport.convert_messages(history, is_codex_backend=True), history)


@pytest.fixture
def a_llm():
    with FakeLLMServer() as srv:
        yield srv


@settings(max_examples=6, deadline=None, phases=_a_SLOW_PHASES, suppress_health_check=_a_FIXTURE_OK)
@given(history=_a_histories())
def test_a_auxiliary_adapter_never_replays_a_checkpoint(a_llm, history):
    client = openai.OpenAI(api_key="test-key", base_url=a_llm.base_url, max_retries=0)
    before = len(a_llm.requests)
    with pytest.raises(openai.APIStatusError):
        _CodexCompletionsAdapter(client, "gpt-5.2").create(messages=history)
    assert len(a_llm.requests) == before + 1
    record = a_llm.requests[-1]
    assert record["path"].endswith("/responses")
    _a_assert_pre_feature(record["body"]["input"], history)


# -- A11: preflight and response capture ----------------------------------------------------------------------


@_a_PURE
@given(entries=st.lists(st.one_of(_a_BLOBS.map(lambda b: ("cp", b)), st.just(("user", "hi"))), min_size=1, max_size=6),
       threshold=st.integers(1, 400_000))
@example(entries=[("cp", "blobA"), ("cp", ""), ("cp", "  "), ("user", "hi")], threshold=4_000)
def test_a_preflight_keeps_context_management_and_non_blank_checkpoints(entries, threshold):
    raw = [{"type": "compaction", "encrypted_content": v} if k == "cp" else {"role": "user", "content": v}
           for k, v in entries]
    items = _preflight_codex_input_items(json.loads(json.dumps(raw)))
    assert _a_wire_checkpoints(items) == [i for i in raw if i.get("type") == "compaction" and i["encrypted_content"].strip()]
    payload = [{"type": "compaction", "compact_threshold": threshold}]
    normalized = _preflight_codex_api_kwargs({
        "model": "gpt-5.6", "instructions": "You are a test.", "input": [{"role": "user", "content": "hi"}],
        "store": False, "context_management": payload,
    })
    assert normalized["context_management"] == payload


@_a_PURE
@given(blobs=st.lists(_a_BLOBS, min_size=1, max_size=4),
       issuer=st.sampled_from(["other:https://api.openai.com/v1", "codex_backend"]))
@example(blobs=["blob123", "  "], issuer="other:https://api.openai.com/v1")
def test_a_compaction_output_items_land_in_the_reasoning_sidecar(blobs, issuer):
    output = [{"type": "compaction", "id": f"cmp_{n}", "encrypted_content": blob} for n, blob in enumerate(blobs)]
    output.append({"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "phase": "final_answer",
                   "content": [{"type": "output_text", "text": "OK", "annotations": []}]})
    response = Response.model_validate({
        "id": "resp_1", "object": "response", "created_at": 0, "status": "completed", "model": "gpt-5.6",
        "output": output, "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
    })
    msg, finish_reason = _normalize_codex_response(response, issuer_kind=issuer)
    assert finish_reason == "stop"
    captured = [i for i in (msg.codex_reasoning_items or []) if i.get("type") == "compaction"]
    assert [i["encrypted_content"] for i in captured] == [b for b in blobs if b.strip()]
    assert all(i["_issuer_kind"] == issuer for i in captured)


# -- A12: the native preflight eval exercises replay, not just a scripted item ------------------------------------


def _a_assert_follow_up_replayed(scenario: dict[str, Any], follow_up: int) -> None:
    requests = scenario["requests"]
    assert requests[follow_up]["replayed_compaction_items"] == 1
    assert requests[follow_up]["replayed_compaction_chars"] == ab_checkpoint_preflight.CHECKPOINT_CHARS
    assert requests[0]["context_management"] and requests[follow_up]["context_management"]


@pytest.mark.parametrize(("reload_history", "over"), [(False, False), (True, True)])
@settings(max_examples=1, deadline=None, phases=_a_SLOW_PHASES, suppress_health_check=_a_FIXTURE_OK)
@given(margin=st.integers(5_000, 60_000))
def test_a_captured_checkpoint_is_replayed_and_defers_local_compression_one_request(reload_history, over, margin):
    threshold = ab_checkpoint_preflight.THRESHOLD
    usage = threshold + margin if over else threshold - 2 * margin
    wire = ab_checkpoint_preflight._FakeResponses()
    try:
        scenario = ab_checkpoint_preflight.scenario_capture(wire, usage_after=usage, reload_history=reload_history)
    finally:
        wire.close()
    assert scenario["turn1_completed"] and scenario["turn2_completed"] and scenario["turn3_completed"]
    assert scenario["checkpoint_chars"] == ab_checkpoint_preflight.CHECKPOINT_CHARS
    _a_assert_follow_up_replayed(scenario, 1)
    assert scenario["preflight_estimate_before_turn2"] is not None
    assert scenario["local_compress_calls_turn2"] == 0
    assert scenario["local_compress_calls_turn3"] == (1 if over else 0)
    ab_checkpoint_preflight._check_replay("capture", scenario)


def test_a_restored_checkpoint_survives_store_reopen_and_restart(tmp_path):
    wire = ab_checkpoint_preflight._FakeResponses()
    try:
        scenario = ab_checkpoint_preflight.scenario_restore(wire, tmp_path)
    finally:
        wire.close()
    assert scenario["turn1_completed"] and scenario["resume_completed"]
    assert scenario["restored_checkpoint_chars"] == ab_checkpoint_preflight.CHECKPOINT_CHARS
    _a_assert_follow_up_replayed(scenario, 0)
    assert scenario["preflight_estimate_fresh_agent"] is not None
    assert scenario["local_compress_calls_resume"] == 0
    ab_checkpoint_preflight._check_replay("restore", scenario)
