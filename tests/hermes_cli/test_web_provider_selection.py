"""Web setup reports the selected backend without interrupting config writes."""

import pytest


@pytest.mark.parametrize("managed,backend", [(True, "firecrawl"), (False, "perplexity"), (False, "exa")])
def test_web_selection_reports_the_backend_it_writes(monkeypatch, managed, backend):
    import hermes_cli.tools_config_providers as providers

    monkeypatch.setattr(providers, "_nous_provider_gate", lambda *a, **kw: True)
    messages = []
    monkeypatch.setattr(providers, "_print_success", messages.append)
    row = {"name": "Test provider", "web_backend": backend, "env_vars": []}
    if managed:
        row["managed_nous_feature"] = "web"
    config = {}
    providers._configure_provider(row, config)
    selected = config["web"]["backend"]
    assert selected == ("nous" if managed else backend)
    assert f"  Web backend set to: {selected}" in messages


def test_picker_prefers_active_backend_over_earlier_env_ready_row(monkeypatch):
    """The configured backend must win even when an earlier row's key is also set.

    Regression for #165860: with both FIRECRAWL_API_KEY and TAVILY_API_KEY set and
    ``web.backend=tavily``, the single-pass scan returned the first env-ready row
    (Firecrawl) before it could reach the active Tavily row.
    """
    from hermes_cli import tools_config

    monkeypatch.setattr(
        tools_config,
        "get_env_value",
        lambda key: "set" if key in {"FIRECRAWL_API_KEY", "TAVILY_API_KEY"} else "",
    )
    rows = [
        {"name": "Firecrawl", "web_backend": "firecrawl",
         "env_vars": [{"key": "FIRECRAWL_API_KEY", "prompt": "Firecrawl key"}]},
        {"name": "Tavily", "web_backend": "tavily",
         "env_vars": [{"key": "TAVILY_API_KEY", "prompt": "Tavily key"}]},
    ]

    assert tools_config._detect_active_provider_index(rows, {"web": {"backend": "tavily"}}) == 1


def test_picker_falls_back_to_first_env_ready_row_when_nothing_active(monkeypatch):
    """With no row serving the configured backend, keep the env-ready fallback intact."""
    from hermes_cli import tools_config

    monkeypatch.setattr(
        tools_config,
        "get_env_value",
        lambda key: "set" if key in {"FIRECRAWL_API_KEY", "TAVILY_API_KEY"} else "",
    )
    rows = [
        {"name": "Firecrawl", "web_backend": "firecrawl",
         "env_vars": [{"key": "FIRECRAWL_API_KEY", "prompt": "Firecrawl key"}]},
        {"name": "Tavily", "web_backend": "tavily",
         "env_vars": [{"key": "TAVILY_API_KEY", "prompt": "Tavily key"}]},
    ]

    assert tools_config._detect_active_provider_index(rows, {"web": {"backend": "exa"}}) == 0
