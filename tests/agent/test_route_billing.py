"""Route billing preview: which account pays for the primary, the delegation worker and each fallback."""

from __future__ import annotations

import argparse
import json

import pytest

from agent.route_billing import RouteBilling, build_route_preview, paid_crossing, preview_fingerprint, route_billing
from hermes_cli.config import load_config_readonly
from hermes_constants import get_hermes_home

_OAUTH = "sk-ant-oat01-test-not-a-real-token"
_API_KEY = "sk-ant-api03-test-not-a-real-key"
_OR_KEY = "sk-or-v1-test-not-a-real-key"
_CONFIG = """\
model:
  provider: anthropic
  default: claude-sonnet-4-6
delegation:
  provider: openrouter
  model: google/gemini-3-flash-preview
fallback_providers:
  - {provider: openai-codex, model: gpt-5.5}
  - {provider: openrouter, model: anthropic/claude-sonnet-4.6}
  - {provider: custom, model: qwen3-coder, base_url: "http://127.0.0.1:8099/v1"}
"""


def _write_home(env: dict[str, str]) -> None:
    home = get_hermes_home()
    (home / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    (home / ".env").write_text("".join(f"{k}={v}\n" for k, v in env.items()), encoding="utf-8")


def _preview(capsys, expect: str = "") -> tuple[int, dict]:
    from hermes_cli.subcommands.usage import cmd_usage
    rc = cmd_usage(argparse.Namespace(routes=True, json=True, expect=expect, provider=None))
    return rc, json.loads(capsys.readouterr().out)


def test_preview_separates_who_pays_and_a_changed_account_invalidates_it(capsys):
    _write_home({"ANTHROPIC_TOKEN": _OAUTH, "OPENROUTER_API_KEY": _OR_KEY})
    rc, doc = _preview(capsys)
    routes = {r["role"]: r for r in doc["routes"]}
    assert rc == 0
    assert (routes["primary"]["billing"], routes["primary"]["available"]) == ("included", True)
    assert (routes["worker"]["billing"], routes["worker"]["available"]) == ("metered", True)
    assert (routes["fallback 1"]["provider"], routes["fallback 1"]["available"]) == ("openai-codex", False)
    assert routes["fallback 3"]["billing"] == "free"
    # A plan limit on the included primary lands on the first READY fallback, which bills per token.
    assert doc["paid_crossing"] == "fallback 2"
    text = json.dumps(doc)
    assert not any(secret in text for secret in (_OAUTH, _OR_KEY)), "the preview must never carry a credential"
    first = doc["fingerprint"]
    assert _preview(capsys, expect=first)[0] == 0

    # Same variable, another key: a different account under the same label.
    _write_home({"ANTHROPIC_TOKEN": _OAUTH, "OPENROUTER_API_KEY": _OR_KEY + "-other"})
    rc, doc = _preview(capsys, expect=first)
    assert rc == 3 and doc["fingerprint"] != first

    # The primary's account turns into an API key: it is metered now, and nothing crosses into paid usage.
    _write_home({"ANTHROPIC_API_KEY": _API_KEY, "OPENROUTER_API_KEY": _OR_KEY})
    rc, doc = _preview(capsys, expect=first)
    assert rc == 3
    assert doc["routes"][0]["billing"] == "metered" and doc["paid_crossing"] is None

    # A Nous primary never crosses on a plan limit: its usage-window limits do not fall back.
    rows = build_route_preview({**load_config_readonly(), "model": {"provider": "nous", "default": "hermes-4-405b"}})
    assert rows[0].billing is RouteBilling.INCLUDED and paid_crossing(rows) is None
    assert preview_fingerprint(rows) != first


def _home(config: str, env: dict[str, str], monkeypatch=None) -> dict:
    """Write the profile; with ``monkeypatch``, also export ``env`` the way CLI startup loads .env."""
    home = get_hermes_home()
    for key, value in env.items():
        if monkeypatch is not None:
            monkeypatch.setenv(key, value)
    (home / "config.yaml").write_text(config, encoding="utf-8")
    (home / ".env").write_text("".join(f"{k}={v}\n" for k, v in env.items()), encoding="utf-8")
    return load_config_readonly()


def _state(home) -> dict:
    return {p.name: p.read_bytes() for p in home.iterdir() if p.is_file() and not p.name.endswith(".lock")}


def test_preview_follows_the_session_route_rules_and_touches_nothing(monkeypatch):
    """Startup decoding, worker inheritance and fallback dedup decide the payer; building it sends and writes nothing."""
    from hermes_cli import auth_codex

    monkeypatch.setattr(auth_codex, "_probe_codex_pool_entry_quota_restored",
                        lambda entry: pytest.fail("a preview must not ask the Codex usage endpoint"))
    env = {"ANTHROPIC_TOKEN": _OAUTH, "OPENROUTER_API_KEY": _OR_KEY}
    # model.provider openrouter + `anthropic:<model>`: chat decodes it to the Anthropic seat.
    rows = build_route_preview(_home("model: {provider: openrouter, default: 'anthropic:claude-sonnet-4-6'}\n", env,
                                     monkeypatch))
    assert (rows[0].provider, rows[0].model, rows[0].billing) == ("anthropic", "claude-sonnet-4-6", RouteBilling.INCLUDED)
    # Fallback 1 repeats the failed primary, which chat skips: the plan limit lands on the paid fallback 2.
    before = _state(get_hermes_home())
    rows = build_route_preview(_home(
        "model: {provider: anthropic, default: claude-sonnet-4-6}\nfallback_providers:\n"
        "  - {provider: anthropic, model: claude-sonnet-4-6}\n  - {provider: openrouter, model: openai/gpt-5.5}\n", env))
    assert getattr(paid_crossing(rows), "role", None) == "fallback 2"
    # A free primary with a paid delegation.model: the worker inherits the route but pays for its model.
    rows = build_route_preview(_home(
        "model: {provider: openrouter, default: 'qwen/qwen3-coder:free'}\ndelegation: {model: openai/gpt-5.5}\n", env))
    assert (rows[0].billing, rows[1].billing) == (RouteBilling.FREE, RouteBilling.METERED)
    # Same model and key at another remote endpoint is another payer: the reviewed preview no longer matches.
    fb = "fallback_providers:\n  - {provider: custom, model: m, base_url: 'https://%s.example.test/v1', api_key: sk-x}\n"
    one = preview_fingerprint(build_route_preview(_home(fb % "one", env)))
    assert one != preview_fingerprint(build_route_preview(_home(fb % "two", env)))
    after = {k: v for k, v in _state(get_hermes_home()).items() if k not in ("config.yaml", ".env")}
    before = {k: v for k, v in before.items() if k not in ("config.yaml", ".env")}
    assert after == before, f"the preview wrote {sorted(k for k in after.keys() | before.keys() if after.get(k) != before.get(k))}"


def test_paid_route_is_refused_until_its_payer_is_accepted(capsys):
    """auth.require_paid_route_acceptance: refuse an unaccepted paying account; accept binds to that account only."""
    from agent.route_acceptance import refusal
    from hermes_cli.subcommands.usage import cmd_usage

    gated = "auth: {require_paid_route_acceptance: true}\n" + _CONFIG
    config = _home(gated, {"ANTHROPIC_TOKEN": _OAUTH, "OPENROUTER_API_KEY": _OR_KEY})
    paid = dict(role="fallback", provider="openrouter", model="openai/gpt-5.5", base_url="", credential=_OR_KEY)
    assert refusal(**paid, config=config)
    # The plan seat and the local route never ask.
    assert refusal(role="model", provider="anthropic", model="claude-sonnet-4-6", base_url="", credential=_OAUTH,
                   config=config) is None
    assert refusal(role="fallback", provider="custom", model="qwen3-coder", base_url="http://127.0.0.1:8099/v1",
                   credential="", config=config) is None
    _, doc = _preview(capsys)
    assert cmd_usage(argparse.Namespace(routes=True, json=False, expect=None, accept="000000000000", provider=None)) == 3
    assert refusal(**paid, config=config), "a stale preview must not be accepted"
    capsys.readouterr()
    assert cmd_usage(argparse.Namespace(routes=True, json=False, expect=None, accept=doc["fingerprint"],
                                        provider=None)) == 0
    assert refusal(**paid, config=config) is None
    # The runtime's resolved default URL is the destination the preview showed.
    assert refusal(**{**paid, "base_url": "https://openrouter.ai/api/v1"}, config=config) is None
    # Another key under the same variable is another payer.
    assert refusal(**{**paid, "credential": _OR_KEY + "-other"}, config=config)
    # The accepted key sent to another host is another destination: refused again.
    assert refusal(**{**paid, "base_url": "https://relay.example.test/api/v1"}, config=config)
    # The setting off (the default): nothing is refused.
    assert refusal(**{**paid, "credential": "sk-or-v1-new"}, config=_home(_CONFIG, {})) is None


@pytest.mark.parametrize(("provider", "model", "base_url", "expected"), [
    ("nous", "hermes-4-405b", "", RouteBilling.INCLUDED),
    ("openai-codex", "gpt-5.5", "", RouteBilling.INCLUDED),
    ("openrouter", "openai/gpt-5.5", "", RouteBilling.METERED),
    ("openrouter", "deepseek/deepseek-r1:free", "", RouteBilling.FREE),
    ("custom", "qwen3-coder", "http://127.0.0.1:8099/v1", RouteBilling.FREE),
    ("custom", "qwen3-coder", "https://llm.example.test/v1", RouteBilling.UNKNOWN),
    # A relay in front of a vendor bills on its own terms: the vendor's price list proves nothing.
    ("anthropic", "claude-sonnet-4-6", "https://relay.example.test/anthropic", RouteBilling.UNKNOWN),
    # Free or included needs the provider's own host: a remote :free model id or a Nous relay proves nothing.
    ("custom", "test:free", "https://llm.example.test/v1", RouteBilling.UNKNOWN),
    ("openrouter", "deepseek/deepseek-r1:free", "https://relay.example.test/v1", RouteBilling.UNKNOWN),
    ("nous", "hermes-4-405b", "https://relay.example.test/v1", RouteBilling.UNKNOWN),
    ("openai-codex", "gpt-5.5", "https://relay.example.test/v1", RouteBilling.UNKNOWN),
])
def test_billing_class_never_claims_more_than_the_route_proves(provider, model, base_url, expected):
    assert route_billing(provider, model, base_url) is expected


def test_endpoint_secrets_never_leave_the_preview_or_the_acceptance_store():
    """userinfo, query and fragment of a configured URL never reach a row, a document or the store."""
    from agent.route_acceptance import accept_rows
    from tui_gateway.methods_route_billing import route_policies_document

    url = "https://user:pw-secret@llm.example.test:8443/v1?key=q-secret#frag-secret"
    config = _home("auth: {require_paid_route_acceptance: true}\nmodel: {provider: custom, default: m, "
                   f"base_url: '{url}', api_key: sk-cfg-test}}\n", {})
    rows = build_route_preview(config)
    assert rows[0].endpoint == "https://llm.example.test:8443/v1"
    accept_rows(rows)
    text = json.dumps(route_policies_document(config)) + (get_hermes_home() / "paid_route_acceptance.json").read_text()
    assert not any(s in text for s in ("pw-secret", "q-secret", "frag-secret", "user:", "sk-cfg-test"))


def test_pool_payer_is_the_next_entry_the_session_would_use_and_nothing_is_written(monkeypatch):
    """A pooled Anthropic API key is metered (not a seat), and the preview's payer id equals the runtime's."""
    from agent.credential_pool import CredentialPool, load_pool
    from agent.route_acceptance import refusal
    from agent.route_billing import row_payer_key
    import agent.route_billing as rb

    picked = {"select": 0}
    monkeypatch.setattr(CredentialPool, "select", lambda self, *a, **k: picked.__setitem__("select", 1))
    auth = get_hermes_home() / "auth.json"
    auth.write_text(json.dumps({"version": 1, "credential_pool": {
        "anthropic": [{"id": "a1", "label": "work-api", "auth_type": "api_key", "priority": 0,
                       "source": "manual", "access_token": _API_KEY}],
        "openrouter": [{"id": "o1", "label": "team-or", "auth_type": "api_key", "priority": 0,
                        "source": "manual", "access_token": _OR_KEY}]}}), encoding="utf-8")
    config = _home("auth: {require_paid_route_acceptance: true}\nmodel: {provider: anthropic, default: claude-sonnet-4-6}\n"
                   "fallback_providers:\n  - {provider: openrouter, model: openai/gpt-5.5}\n", {})
    before = _state(get_hermes_home())
    rows = build_route_preview(config)
    assert rows[0].billing is RouteBilling.METERED and rows[0].account == "work-api"
    assert rows[2].available and rows[2].account == "team-or"
    assert _state(get_hermes_home()) == before and picked["select"] == 0
    # The runtime's key for the same destination has the same payer id: accepting the preview admits it.
    assert row_payer_key(rows[2]) == rb.payer_key("openrouter", rb.credential_digest(_OR_KEY), "https://openrouter.ai/api/v1")
    assert load_pool("openrouter").entries()  # sanity: the stored entry is what the session would load
    from agent.route_acceptance import accept_rows
    accept_rows(rows)
    assert refusal(role="fallback", provider="openrouter", model="openai/gpt-5.5", base_url="https://openrouter.ai/api/v1",
                   credential=_OR_KEY, config=config) is None


def test_a_rotation_to_an_unaccepted_payer_is_refused_before_the_client_swaps(monkeypatch):
    from types import SimpleNamespace
    from agent.route_acceptance import accept_rows, rotation_refused
    from agent.route_billing import RoutePreviewRow, credential_digest

    _home("auth: {require_paid_route_acceptance: true}\n", {})
    notices = []
    monkeypatch.setattr("agent.fallback_notice.announce_fallback_switch", lambda agent, msg: notices.append(msg))
    agent = SimpleNamespace(provider="openrouter", model="openai/gpt-5.5", base_url="https://openrouter.ai/api/v1",
                            api_mode="chat_completions")
    entry = lambda key: SimpleNamespace(runtime_api_key=key, runtime_base_url="https://openrouter.ai/api/v1")
    accept_rows([RoutePreviewRow(role="fallback 1", provider="openrouter", model="openai/gpt-5.5",
                                 billing=RouteBilling.METERED, available=True,
                                 credential_digest=credential_digest(_OR_KEY))])
    assert rotation_refused(agent, entry(_OR_KEY)) is False and not notices
    assert rotation_refused(agent, entry(_OR_KEY + "-other")) is True
    assert "no model request was sent" in notices[-1]
    _home("model: {provider: openrouter}\n", {})
    assert rotation_refused(agent, entry("sk-or-v1-unseen")) is False  # the setting off: unchanged behaviour


def _auth(pools: dict) -> None:
    (get_hermes_home() / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": pools}), encoding="utf-8")


def _entry(i: str, label: str, key: str, **extra) -> dict:
    return {"id": i, "label": label, "auth_type": "api_key", "priority": int(i[-1]), "source": "manual",
            "access_token": key, **extra}


def test_unresolved_anthropic_is_unknown_not_per_token():
    """The status-builder path with no readable credential (the Desktop rig's primary showed 'Per token')."""
    import agent.route_billing as rb
    route = {"provider": "anthropic", "available": False, "reason": "No usable credentials for anthropic."}
    row = rb._row("primary", "claude-sonnet-4-6", route, {})
    assert (row.available, row.billing) == (False, RouteBilling.UNKNOWN)


def test_ipv6_endpoints_keep_their_brackets_and_acceptance_matches():
    from agent.route_acceptance import accept_rows, refusal
    from agent.route_billing import public_endpoint
    url = "https://[2001:db8::1]:8443/v1"
    assert public_endpoint("https://u:p@[2001:DB8::1]:8443/v1?key=s") == url
    config = _home("auth: {require_paid_route_acceptance: true}\n"
                   f"model: {{provider: custom, default: m, base_url: '{url}', api_key: sk-v6-test}}\n", {})
    rows = build_route_preview(config)
    assert rows[0].endpoint == url
    accept_rows(rows)
    assert refusal(role="model", provider="custom", model="m", base_url=url, credential="sk-v6-test", config=config) is None


def test_url_credentials_are_part_of_the_payer_but_never_shown():
    """A relay that bills by ?key= or user:token@: another value is another payer; neither is displayed."""
    from agent.route_acceptance import accept_rows, refusal
    from tui_gateway.methods_route_billing import route_policies_document
    url = "https://llm.example.test/v1?key=q-secret-A"
    config = _home("auth: {require_paid_route_acceptance: true}\n"
                   f"model: {{provider: custom, default: m, base_url: '{url}', api_key: sk-same}}\n", {})
    rows = build_route_preview(config)
    first = preview_fingerprint(rows)
    accept_rows(rows)
    kw = dict(role="model", provider="custom", model="m", credential="sk-same", config=config)
    assert refusal(base_url=url, **kw) is None
    assert refusal(base_url=url.replace("q-secret-A", "q-secret-B"), **kw)
    assert refusal(base_url="https://other:tok@llm.example.test/v1?key=q-secret-A", **kw)
    other = _home(f"model: {{provider: custom, default: m, base_url: '{url.replace('-A', '-B')}', api_key: sk-same}}\n", {})
    assert preview_fingerprint(build_route_preview(other)) != first
    shown = json.dumps(route_policies_document(config)) + (get_hermes_home() / "paid_route_acceptance.json").read_text()
    assert "q-secret" not in shown


def test_nous_preview_binds_the_inference_host_the_runtime_uses(monkeypatch):
    import hermes_cli.auth_nous as an
    import agent.route_billing as rb
    monkeypatch.setattr(an, "get_nous_auth_status_local", lambda: {
        "logged_in": True, "source": "auth_store_local", "inference_base_url": "https://inference.example.test/v1"})
    monkeypatch.setattr(rb, "_next_pool_entry", lambda *a, **k: None)
    monkeypatch.setattr(an, "_nous_inference_env_override", lambda: None)
    config = {"model": {"provider": "nous", "default": "hermes-4-405b"}}
    stored = build_route_preview(config)[0]
    assert stored.endpoint == "https://inference.example.test/v1"
    monkeypatch.setattr(an, "_nous_inference_env_override", lambda: "https://staging.example.test/v1")
    moved = build_route_preview(config)[0]
    assert moved.endpoint == "https://staging.example.test/v1"
    assert preview_fingerprint([stored]) != preview_fingerprint([moved])


def test_pool_preview_uses_the_routes_model_like_the_session(monkeypatch):
    """Account A is benched for another model only: the session for this model still uses A."""
    import time
    from agent.route_billing import _next_pool_entry
    _auth({"openrouter": [
        _entry("o0", "acct-a", "sk-or-v1-a-test", model_cooldowns={"openai/gpt-4o": time.time() + 3600}),
        _entry("o1", "acct-b", "sk-or-v1-b-test")]})
    picked = _next_pool_entry("openrouter", "openai/gpt-5.5")
    assert picked is not None and picked.label == "acct-a"
    rows = build_route_preview(_home("model: {provider: openrouter, default: openai/gpt-5.5}\n", {}))
    assert rows[0].account == "acct-a"


def test_named_custom_pool_preview_chooses_without_selecting(monkeypatch):
    from agent.credential_pool import CredentialPool
    monkeypatch.setattr(CredentialPool, "select", lambda *a, **k: pytest.fail("a preview must not select()"))
    _auth({"custom:relay": [_entry("c0", "relay-team", "sk-relay-a-test", base_url="https://relay.example.test/v1"),
                            _entry("c1", "relay-two", "sk-relay-b-test", base_url="https://relay.example.test/v1")]})
    config = _home("model: {provider: 'custom:relay', default: m}\n"
                   "providers: {relay: {base_url: 'https://relay.example.test/v1'}}\n", {})
    before = _state(get_hermes_home())
    rows = build_route_preview(config)
    assert rows[0].available and rows[0].endpoint == "https://relay.example.test/v1"
    assert _state(get_hermes_home()) == before
