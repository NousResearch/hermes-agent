"""Selected-credential speed ceiling regression for #135024 (no live accounts)."""
import base64
import json
from types import SimpleNamespace

from agent import model_metadata as mm
from agent.client_lifecycle import ClientLifecycleMixin
from agent.fast_mode import effective_request_overrides
from agent.transports.codex import ResponsesApiTransport

BASE = "https://chatgpt.com/backend-api/codex"


def token(account):
    payload = {"https://api.openai.com/auth": {"chatgpt_account_id": account}}
    return "test." + base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=") + ".test"


def test_rotation_restores_requested_tier(monkeypatch):
    monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
    seen = []

    def get(url, **kwargs):
        account = kwargs["headers"]["ChatGPT-Account-ID"]
        seen.append(account)
        tiers = ["priority", "ultrafast"] if account == "B" else ["priority"]
        return SimpleNamespace(status_code=200, json=lambda: {"models": [{
            "slug": "gpt-6-astra", "context_window": 272000,
            "service_tiers": [{"id": tier} for tier in tiers],
        }]})

    monkeypatch.setattr(mm.model_metadata_http, "get", get)
    agent = SimpleNamespace(
        provider="openai-codex", api_mode="codex_responses", base_url=BASE,
        api_key=token("B"), model="gpt-6-astra-900k", service_tier="ultrafast",
        request_overrides={"service_tier": "ultrafast"}, _client_kwargs={},
        _reapply_route_client_config=lambda **kwargs: None,
        _replace_primary_openai_client=lambda **kwargs: None,
    )
    emitted = []
    for account in ("B", "A", "B"):
        entry = SimpleNamespace(id=account, access_token=token(account), base_url=BASE)
        assert ClientLifecycleMixin._swap_credential(agent, entry)
        overrides = effective_request_overrides(agent)
        wire = ResponsesApiTransport().build_kwargs(
            model=agent.model, messages=[{"role": "user", "content": "hello"}], tools=[],
            request_overrides=overrides, provider=agent.provider, base_url=BASE, is_codex_backend=True,
        )
        emitted.append(wire.get("service_tier"))
        assert wire["model"] == "gpt-6-astra"
        assert agent.request_overrides == {"service_tier": "ultrafast"}
        assert agent.service_tier == "ultrafast"
    assert emitted == ["ultrafast", "priority", "ultrafast"]
    assert seen == ["B", "A"]


def test_catalog_ceiling_unknown_expiry_and_route_isolation(monkeypatch):
    from agent import codex_service_tiers as tiers
    from agent.fast_mode import effective_request_overrides

    monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
    monkeypatch.setattr(tiers, "_catalogs", {})
    clock = [10000.0]
    monkeypatch.setattr(tiers.time, "time", lambda: clock[0])
    catalog = [{"slug": "gpt-6-astra", "context_window": 272000, "service_tiers": []}]
    calls = []
    failed = [False]

    def get(url, **kwargs):
        calls.append((url, kwargs["headers"]["ChatGPT-Account-ID"]))
        if failed[0]:
            raise RuntimeError("offline")
        return SimpleNamespace(status_code=200, json=lambda: {"models": catalog})

    monkeypatch.setattr(mm.model_metadata_http, "get", get)
    agent = SimpleNamespace(provider="openai-codex", api_mode="codex_responses", base_url=BASE,
                            api_key=token("C"), model="gpt-6-astra", request_overrides={"service_tier": "ultrafast"})
    assert "service_tier" not in effective_request_overrides(agent)
    # Empty lists are explicit Standard-only; absent fields mean unknown.
    catalog[0] = {"slug": "gpt-6-astra", "context_window": 272000}
    agent.api_key = token("D")
    assert effective_request_overrides(agent)["service_tier"] == "ultrafast"
    catalog[0]["additional_speed_tiers"] = ["fast", "ultrafast"]
    agent.api_key = token("E")
    agent.request_overrides = {"service_tier": "priority"}
    assert effective_request_overrides(agent)["service_tier"] == "priority"
    agent.request_overrides = {}
    assert effective_request_overrides(agent) == {}
    agent.request_overrides = {"service_tier": "ultrafast"}
    agent.model = "another-model"
    assert effective_request_overrides(agent)["service_tier"] == "ultrafast"
    agent.model = "gpt-6-astra"
    agent.api_key = token("C")
    assert "service_tier" not in effective_request_overrides(agent)
    clock[0] += 3601
    failed[0] = True
    assert effective_request_overrides(agent)["service_tier"] == "ultrafast"
    count = len(calls)
    assert effective_request_overrides(agent)["service_tier"] == "ultrafast"
    assert len(calls) == count  # negative discovery cache, no per-request probing
    for mode, provider, base in [("codex", "openai-codex", BASE),
                                 ("codex_responses", "openai", BASE),
                                 ("codex_responses", "openai-codex", "https://proxy.example/codex")]:
        agent.api_mode, agent.provider, agent.base_url = mode, provider, base
        assert effective_request_overrides(agent)["service_tier"] == "ultrafast"
    assert len(calls) == count

    # Codex's legacy ModelPreset fixture explicitly has an empty modern list
    # alongside legacy fast; serde defaults can produce this transitional shape.
    assert tiers._advertised_tiers({"service_tiers": [], "additional_speed_tiers": ["fast"]}) == frozenset({"priority"})
    assert tiers._advertised_tiers({"service_tiers": [{"id": "priority"}],
                                    "additional_speed_tiers": ["fast", "ultrafast"]}) == frozenset({"priority"})


def test_ultrafast_is_offered_on_the_codex_plan_only_when_its_catalog_lists_it(monkeypatch):
    """The Codex backend accepts ``service_tier: ultrafast`` from a plan without the entitlement and
    silently serves the default tier, so /fast must follow the account's own catalog (per model)."""
    from agent import codex_service_tiers
    from agent.codex_service_tiers import ultrafast_offered

    monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
    monkeypatch.setattr(codex_service_tiers, "_catalogs", {})

    def get(url, **kwargs):
        tiers = {"A": {"gpt-6-astra": ["priority", "ultrafast"], "gpt-6.1-sol": ["priority"]},
                 "B": {"gpt-6-astra": ["priority", "ultrafast"], "gpt-6.1-sol": ["priority", "ultrafast"]}}
        account = kwargs["headers"]["ChatGPT-Account-ID"]
        return SimpleNamespace(status_code=200, json=lambda: {"models": [
            {"slug": slug, "context_window": 272000, "service_tiers": [{"id": t} for t in ids]}
            for slug, ids in tiers[account].items()]})

    monkeypatch.setattr(mm.model_metadata_http, "get", get)
    codex = {"provider": "openai-codex", "base_url": BASE}
    assert ultrafast_offered("gpt-6-astra", **codex, access_token=token("A"))
    assert not ultrafast_offered("gpt-6.1-sol-900k", **codex, access_token=token("A"))  # plan lacks Sol Ultrafast
    assert ultrafast_offered("gpt-6.1-sol-900k", **codex, access_token=token("B"))
    # The API key route is not plan-gated; an unreadable catalog never refuses.
    assert ultrafast_offered("gpt-6.1-sol", provider="openai-api", base_url="https://api.openai.com/v1")
    monkeypatch.setattr(mm.model_metadata_http, "get", lambda url, **kw: SimpleNamespace(status_code=503, json=dict))
    assert ultrafast_offered("gpt-6.1-sol", **codex, access_token=token("C"))


def test_catalog_raises_the_effort_ceiling_for_models_the_table_does_not_know(monkeypatch):
    """A model released after the built-in ladder keeps the top level its account catalog lists, on the
    wire and in labels; the catalog never removes a level, and never reaches a non-Codex endpoint."""
    from agent import codex_service_tiers as tiers
    from agent.reasoning_effort import effort_display_label

    monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
    monkeypatch.setattr(tiers, "_catalogs", {})
    monkeypatch.setattr(tiers, "_account_catalog_token", lambda _key: token("F"))
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        listed = {"gpt-9-nova": ["low", "medium", "high", "xhigh", "max", "ultra"], "gpt-9-mini": ["low", "medium"]}
        return SimpleNamespace(status_code=200, json=lambda: {"models": [
            {"slug": slug, "context_window": 272000, "supported_reasoning_levels": [{"effort": e} for e in levels]}
            for slug, levels in listed.items()]})

    monkeypatch.setattr(mm.model_metadata_http, "get", get)

    def wire(model, effort, provider="openai-codex", base=BASE):
        kwargs = ResponsesApiTransport().build_kwargs(
            model=model, messages=[{"role": "user", "content": "hi"}], tools=[], provider=provider, base_url=base,
            is_codex_backend=provider == "openai-codex", reasoning_config={"enabled": effort != "none", "effort": effort})
        return kwargs["reasoning"]["effort"]

    def label(effort):
        return effort_display_label(effort, "openai-codex", "gpt-9-nova", "codex_responses", BASE)

    assert label("max") == "max (sends xhigh on this route)" and not calls  # a label never probes the network
    assert [wire("gpt-9-nova", e) for e in ("max", "ultra", "none")] == ["max", "max", "none"]
    assert wire("gpt-9-nova-900k", "max") == "max"
    assert label("max") == "max"
    assert [wire("gpt-9-mini", e) for e in ("max", "none")] == ["xhigh", "none"]
    assert wire("gpt-9-nova", "max", base="https://proxy.example/codex") == "xhigh"
    assert len(calls) == 1
