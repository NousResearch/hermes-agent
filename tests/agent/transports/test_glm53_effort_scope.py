"""GLM-5.3 ``medium`` never reaches Z.AI's own hosts, and only those hosts are clamped.

Z.AI answers ``reasoning_effort: "medium"`` for glm-5.3 / -flash / -flashx with HTTP 400 code
1210 ("please use low, high, or max") on /api/paas/v4 and /api/coding/paas/v4 (measured
2026-11-20); a reseller of the same model accepted it, so the rule is keyed on the parsed host.
"""

from __future__ import annotations

import pytest

from agent.transports.chat_completions import _reasoning_config_for_model

FIRST_PARTY = ("https://api.z.ai/api/paas/v4", "https://api.z.ai/api/coding/paas/v4",
               "https://open.bigmodel.cn/api/paas/v4", "https://API.Z.AI./api/paas/v4")
FOREIGN = ("https://inference-api.nousresearch.com/v1", "https://api.z.ai.attacker.example/v1",
           "https://api.z.ai@attacker.example/v1", "https://attacker.example/?next=api.z.ai",
           "https://notz.ai/v1", None)


def _sent_effort(path: str, model: str, base_url: str | None) -> str | None:
    cfg = {"enabled": True, "effort": "medium"}
    if path == "transport":
        return _reasoning_config_for_model(model, cfg, base_url)["effort"]
    from agent.auxiliary_client import _build_call_kwargs

    kwargs = _build_call_kwargs(provider="custom", model=model, messages=[{"role": "user", "content": "hi"}],
                                reasoning_config=cfg, base_url=base_url, task="moa_reference")
    return kwargs.get("reasoning_effort") or ((kwargs.get("extra_body") or {}).get("reasoning") or {}).get("effort")


@pytest.mark.parametrize("path", ["transport", "auxiliary"])
@pytest.mark.parametrize("base_url", FIRST_PARTY)
@pytest.mark.parametrize("model", ["glm-5.3", "glm-5.3-flash"])
def test_medium_lands_on_high_on_zai_hosts(path, base_url, model):
    assert _sent_effort(path, model, base_url) == "high"


@pytest.mark.parametrize("path", ["transport", "auxiliary"])
@pytest.mark.parametrize("base_url", FOREIGN)
def test_other_hosts_keep_the_requested_level(path, base_url):
    if path == "auxiliary" and base_url is None:
        pytest.skip("aux calls always carry an endpoint")
    assert _sent_effort(path, "glm-5.3", base_url) == "medium"


@pytest.mark.parametrize("base_url", FIRST_PARTY)
def test_route_effort_reports_the_wire_level(base_url):
    """The Desktop pill and session.info.reasoning_effort_wire read route_effort, so the host
    rewrite the transport applies last has to be visible there too."""
    from agent.reasoning_effort import route_effort

    assert route_effort("medium", "zai", "glm-5.3", "chat_completions", base_url) == "high"
    assert route_effort("low", "zai", "glm-5.3", "chat_completions", base_url) == "low"


def test_route_effort_keeps_medium_for_a_reseller():
    from agent.reasoning_effort import route_effort

    assert route_effort("medium", "nous", "z-ai/glm-5.3-prime", "chat_completions",
                        "https://inference-api.nousresearch.com/v1") == "medium"
