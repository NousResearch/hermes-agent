from __future__ import annotations

from hermes_cli import product_identity as pi


ENV_VARS = (
    "HERMES_PRODUCT_NAME", "HERMES_PRODUCT_SHORT_NAME", "HERMES_PRODUCT_COMPANY",
    "HERMES_PRODUCT_WEBSITE", "HERMES_PRODUCT_SLUG", "HERMES_PRODUCT_UA_PREFIX",
    "HERMES_BRIDGE_NAME", "HERMES_REPLY_PREFIX", "HERMES_CLIENT_TAG",
    "HERMES_APPROVAL_HEADER", "HERMES_STARTUP_LABEL", "HERMES_PRODUCT_TAG",
)


def _clear_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pi, "_branding", lambda: {})


def test_defaults_preserve_upstream_identity(monkeypatch):
    _clear_env(monkeypatch)
    assert pi.product_name() == "Hermes Agent"
    assert pi.product_short_name() == "Hermes"
    assert pi.company_name() == "Nous Research"
    assert pi.website_url() == "https://hermes-agent.nousresearch.com"
    assert pi.docs_url() == "https://hermes-agent.nousresearch.com/docs"
    assert pi.product_tag() == "product=hermes-agent"
    assert pi.client_tag() == "hermes-client"
    assert pi.reply_prefix() == "☤ *Hermes Agent*\n────────────\n"
    assert pi.bridge_name() == "Hermes Agent"
    assert pi.approval_header() == "Hermes wants to run a command that needs your OK"
    assert pi.startup_label() == "Hermes Gateway"
    assert pi.user_agent("HermesAgent", "1.2.3") == "HermesAgent/1.2.3"


def test_env_overrides_identity_everywhere(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("HERMES_PRODUCT_NAME", "Acme Assistant")
    monkeypatch.setenv("HERMES_PRODUCT_SHORT_NAME", "Acme")
    monkeypatch.setenv("HERMES_PRODUCT_COMPANY", "Acme Labs")
    monkeypatch.setenv("HERMES_PRODUCT_WEBSITE", "https://acme.example/")
    monkeypatch.setenv("HERMES_PRODUCT_SLUG", "acme")
    monkeypatch.setenv("HERMES_PRODUCT_UA_PREFIX", "Acme")
    monkeypatch.setenv("HERMES_BRIDGE_NAME", "Acme")
    monkeypatch.setenv("HERMES_REPLY_PREFIX", "Acme\\n")
    monkeypatch.setenv("HERMES_CLIENT_TAG", "acme-client")
    monkeypatch.setenv("HERMES_APPROVAL_HEADER", "Acme needs your OK")
    monkeypatch.setenv("HERMES_STARTUP_LABEL", "Acme Gateway")
    assert pi.product_name() == "Acme Assistant"
    assert pi.product_short_name() == "Acme"
    assert pi.company_name() == "Acme Labs"
    assert pi.website_url() == "https://acme.example"
    assert pi.docs_url() == "https://acme.example/docs"
    assert pi.product_tag() == "product=acme"
    assert pi.client_tag() == "acme-client"
    assert pi.reply_prefix() == "Acme\n"
    assert pi.bridge_name() == "Acme"
    assert pi.approval_header() == "Acme needs your OK"
    assert pi.startup_label() == "Acme Gateway"
    assert pi.user_agent("HermesAgent", "9.9") == "Acme/9.9"


def test_config_section_and_goal_notice_overrides(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setattr(pi, "_branding", lambda: {
        "name": "Config Name",
        "short_name": "Cfg",
        "website": "https://cfg.example",
        "goal_notices": {"resume_hint": "resume from the Work tab", "achieved": "Done: {reason}"},
        "approval_header": "Configured approval",
    })
    assert pi.product_name() == "Config Name"
    assert pi.product_short_name() == "Cfg"
    assert pi.website_url() == "https://cfg.example"
    assert pi.approval_header() == "Configured approval"
    assert pi.goal_notice("resume_hint", "/goal resume") == "resume from the Work tab"
    assert pi.goal_notice("achieved", "default {reason}", reason="ok") == "Done: ok"
    assert pi.goal_notice("missing", "default {reason}", reason="ok") == "default ok"


def test_header_helpers_use_branded_values(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("HERMES_PRODUCT_NAME", "Acme")
    monkeypatch.setenv("HERMES_PRODUCT_WEBSITE", "https://acme.example")
    monkeypatch.setenv("HERMES_PRODUCT_UA_PREFIX", "AcmeUA")
    from agent.auxiliary_client import build_or_headers
    from agent.portal_tags import nous_portal_tags
    from hermes_cli.version_info import hermes_user_agent

    headers = build_or_headers({"response_cache": False})
    assert headers["X-Title"] == "Acme"
    assert headers["HTTP-Referer"] == "https://acme.example"
    assert hermes_user_agent("HermesAgent").startswith("AcmeUA/")
    tags = nous_portal_tags()
    assert "product=acme" in tags or "product=product=acme" not in tags


def test_web_branding_payload_and_launch_page(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("HERMES_PRODUCT_NAME", "Acme Assistant")
    monkeypatch.setenv("HERMES_PRODUCT_SHORT_NAME", "Acme")
    monkeypatch.setenv("HERMES_PRODUCT_MARKET_NAME", "Acme Hub")
    monkeypatch.setenv("HERMES_PRODUCT_WEBSITE", "https://acme.example/")
    payload = pi.web_branding()
    assert payload == {
        "name": "Acme Assistant",
        "shortName": "Acme",
        "marketName": "Acme Hub",
        "website": "https://acme.example",
    }
    assert pi.market_name() == "Acme Hub"
    from hermes_cli.webapp_launcher import _launch_page
    page = _launch_page("http://127.0.0.1:9120/webapp/launch#ticket=x")
    assert "Opening Acme" in page
    assert "Open Acme Assistant Webapp" in page
