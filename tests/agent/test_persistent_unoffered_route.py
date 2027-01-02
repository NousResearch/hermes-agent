"""With Persistent selected, a model or route that does not offer it is sent the chat's ordinary effort,
never the route's strongest level, and every label says what is sent. The selection itself stays."""
from types import SimpleNamespace

import pytest

from agent import codex_persistent_turn as cpt
from agent import codex_service_tiers as tiers
from agent.chat_completion_helpers import _build_api_kwargs_for_mode
from agent.codex_runtime import _codex_turn_effort
from agent.reasoning_effort import effort_display_label, session_effort_wire

CODEX_URL = "https://chatgpt.com/backend-api/codex"
ROUTE = {"provider": "openai-codex", "base_url": CODEX_URL, "api_key": "fake", "api_mode": "codex_responses",
         "model": "gpt-6.3-astra"}
PERSISTENT = {"enabled": True, "effort": "persistent"}
BUDGET = {"instructions": "Work until done.", "deadline_template": "Deadline: {{ deadline }}.",
          "budget_seconds": 86400, "refresh_interval_seconds": 43200}
CATALOG = {"slug": "gpt-6.3-astra", "supported_reasoning_levels": [{"effort": "max"}, {"effort": "persistent"}],
           "model_messages": {"persistent_instructions": "Catalog persistent text.", "persistent_turn_budget": BUDGET}}
MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
SOL = ("openai-codex", "gpt-6.2-sol", "codex_responses", CODEX_URL)
ASTRA = ("openai-codex", "gpt-6.3-astra", "codex_responses", CODEX_URL)


def _profile(monkeypatch, effort):
    from hermes_cli import config
    monkeypatch.setattr(config, "load_config_readonly", lambda: {"agent": {"reasoning_effort": effort}})


@pytest.fixture(autouse=True)
def profile_high(monkeypatch):
    _profile(monkeypatch, "high")


@pytest.fixture
def chat(monkeypatch):
    from run_agent import AIAgent
    monkeypatch.setattr(tiers, "persistent_messages_for_model",
                        lambda token, base, model: tiers._advertised_persistent_messages(CATALOG))
    agent = AIAgent(**ROUTE, session_id="chat", quiet_mode=True, platform="cli", skip_memory=True,
                    reasoning_config=dict(PERSISTENT))
    yield agent
    agent.close()


def request(agent):
    return _build_api_kwargs_for_mode(agent, [dict(m) for m in MESSAGES])


def persistent_items(kwargs):
    return [i["content"][0]["text"] for i in kwargs["input"]
            if i.get("role") == "developer" and cpt._generated_text(i["content"][0]["text"])]


def test_a_model_without_persistent_is_sent_the_ordinary_effort_and_the_selection_stays(chat):
    first = request(chat)
    assert first["reasoning"]["effort"] == "disabled" and len(persistent_items(first)) == 2
    chat.model = "gpt-6.2-sol"
    on_sol = request(chat)
    assert on_sol["reasoning"]["effort"] == "high" and persistent_items(on_sol) == []  # not max
    assert chat.reasoning_config == PERSISTENT and chat._wire_reasoning_config == {"enabled": True, "effort": "high"}
    chat.model = "gpt-6.3-astra"
    back = request(chat)
    assert back["reasoning"]["effort"] == "disabled" and back["input"] == first["input"]  # the ledger is replayed


@pytest.mark.parametrize("configured", ["persistent", None])
def test_a_profile_without_a_level_of_its_own_sends_the_default_effort(chat, monkeypatch, configured):
    _profile(monkeypatch, configured)
    chat.model = "gpt-6.2-sol"
    sent = request(chat)["reasoning"]["effort"]
    assert sent == "medium"  # never max, never disabled
    assert session_effort_wire("persistent", *SOL) == sent  # and the apps are told the same level


def _agent(provider, model, base_url, api_mode="codex_responses", effort="persistent"):
    return SimpleNamespace(provider=provider, model=model, base_url=base_url, api_mode=api_mode,
                           reasoning_config={"enabled": True, "effort": effort})


@pytest.mark.parametrize("provider,model,base_url,api_mode", [
    ("openai-codex", "gpt-6.2-sol", CODEX_URL, "codex_responses"),
    ("openai-codex", "gpt-6.2-astra", CODEX_URL, "codex_app_server"),
    ("openrouter", "openai/gpt-6.3-astra", "https://openrouter.ai/api/v1", "chat_completions"),
    ("anthropic", "claude-opus-5-5", "https://api.anthropic.com", "anthropic_messages"),
    ("custom", "gpt-6.3-astra", "https://endpoint.example/v1", "codex_responses"),
])
def test_routes_without_persistent_get_the_ordinary_effort(provider, model, base_url, api_mode):
    assert cpt.request_reasoning(_agent(provider, model, base_url, api_mode)) == ({"enabled": True, "effort": "high"}, True)


@pytest.mark.parametrize("provider,model,base_url,api_mode", [
    ("openai-codex", "gpt-6.3-astra", CODEX_URL, "codex_responses"),
    ("openai-codex", "gpt-6.3-astra", CODEX_URL, "codex_app_server"),
    ("openai-api", "gpt-6.3-astra", "https://api.openai.com/v1", "codex_responses"),
    ("custom", "gpt-6.3-astra", CODEX_URL, "codex_responses"),
])
def test_routes_that_offer_persistent_keep_it(provider, model, base_url, api_mode):
    assert cpt.request_reasoning(_agent(provider, model, base_url, api_mode)) == (PERSISTENT, False)


def test_other_levels_and_thinking_off_are_sent_as_selected():
    assert cpt.request_reasoning(_agent(*SOL[:2], CODEX_URL, effort="max")) == ({"enabled": True, "effort": "max"}, False)
    off = SimpleNamespace(provider="openai-codex", model="gpt-6.2-sol", base_url=CODEX_URL,
                          reasoning_config={"enabled": False, "effort": "persistent"})
    assert cpt.request_reasoning(off) == ({"enabled": False, "effort": "persistent"}, False)
    assert cpt.request_reasoning(SimpleNamespace(reasoning_config=None)) == (None, False)


def test_the_app_server_runtime_follows_the_wire_model():
    agent = SimpleNamespace(provider="openai-codex", base_url=CODEX_URL, api_mode="codex_app_server",
                            reasoning_config=dict(PERSISTENT))
    assert _codex_turn_effort(agent, "gpt-6.3-astra") == "persistent"
    assert _codex_turn_effort(agent, "gpt-6.2-astra") == "high"


def test_labels_name_the_effort_that_is_sent(monkeypatch):
    assert effort_display_label("persistent", *ASTRA) == "persistent"
    assert effort_display_label("persistent", *SOL) == "persistent (sends high on this route)"
    assert effort_display_label("persistent", "openai-codex", "gpt-6.2-sol", "codex_responses") == (
        "persistent (sends high on this route)")  # the CLI's /reasoning passes no base_url
    assert session_effort_wire("persistent", *ASTRA) == "persistent"
    assert session_effort_wire("persistent", *SOL) == "high"
    assert session_effort_wire("persistent", "openrouter", "openai/gpt-6.3-astra") == "high"
    # A level the ordinary effort itself has to be clamped to is named as the route takes it.
    _profile(monkeypatch, "ultra")
    assert effort_display_label("persistent", *SOL) == "persistent (sends max on this route)"
    _profile(monkeypatch, "none")
    assert effort_display_label("persistent", *SOL) == "persistent (sends none on this route)"
    assert session_effort_wire("persistent", *SOL) == "none"
    # A profile that is unset (the shipped default) or itself says persistent has no level of its own:
    # a Responses request then carries medium, and the label and the apps' pill name it.
    for unset in ("persistent", None):
        _profile(monkeypatch, unset)
        assert effort_display_label("persistent", *SOL) == "persistent (sends medium on this route)"
        assert effort_display_label("persistent", "openai-codex", "gpt-6.2-sol", "auto") == (
            "persistent (sends medium on this route)")  # the CLI before its first turn: the configured runtime
        assert session_effort_wire("persistent", *SOL) == "medium"
        # Codex's own runtime picks its default itself: nothing to name there.
        assert session_effort_wire("persistent", "openai-codex", "gpt-6.2-sol", "codex_app_server", CODEX_URL) == ""
    # Other clamped levels keep their label.
    assert effort_display_label("ultra", "openai-codex", "gpt-5.6-sol").startswith("ultra (sends max")


@pytest.mark.parametrize(("model", "shown"), [
    ("gpt-6.2-sol", "persistent (sends high on this route)"), ("gpt-6.3-astra", "persistent"),
])
def test_config_get_names_what_is_sent(monkeypatch, model, shown):
    """Desktop and the terminal UI print this value for ``/reasoning``."""
    from gateway import session_config
    from tui_gateway import server
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"agent": {"reasoning_effort": "high"}})
    agent = SimpleNamespace(provider="openai-codex", model=model, api_mode="codex_responses",
                            base_url="https://chatgpt.com/backend-api/codex", service_tier=None,
                            reasoning_config={"enabled": True, "effort": "persistent"})
    authority = SimpleNamespace(sessions={"s": SimpleNamespace(source=None)})
    got = session_config._reasoning(agent, None, {}, SimpleNamespace(authority=authority), SimpleNamespace(session_id="s"))
    assert got["value"] == shown
    monkeypatch.setitem(server._sessions, "s", {"agent": agent})
    assert server._cfg_get_reasoning({"session_id": "s"})["value"] == shown
