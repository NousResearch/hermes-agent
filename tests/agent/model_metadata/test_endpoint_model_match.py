"""Which entry of an endpoint's live ``/models`` catalog answers a model id (#87431)."""

from __future__ import annotations

import pytest

import agent.model_metadata as mm

BIG, SMALL = 1_048_576, 8_192
BASE_URL = "https://models.example.com/v1"


def _serve(monkeypatch, *rows: tuple[str, int | None]) -> None:
    """Answer the endpoint probe with *rows*, in order, through the real ``/models`` parser."""
    payload = {"data": [{"id": name, "context_length": length} for name, length in rows]}
    catalog = mm._parse_models_payload(payload)
    monkeypatch.setattr(mm, "fetch_endpoint_model_metadata", lambda *_args, **_kwargs: catalog)


@pytest.mark.parametrize(("model", "rows"), [
    pytest.param("~moonshotai/kimi-k3-pro", [("moonshotai/kimi-k3", SMALL), ("moonshotai/kimi-k3-pro", BIG)],
                 id="shorter-sibling-listed-first"),
    pytest.param("moonshotai/kimi-k3-pro", [("kimi-k3", SMALL), ("kimi-k3-pro", BIG)], id="catalog-without-vendors"),
    pytest.param("~b/kimi-k3", [("a/kimi-k3", SMALL), ("b/kimi-k3", BIG)], id="other-vendor-listed-first"),
    pytest.param("MoonshotAI/Kimi-Latest", [("a/b", SMALL), ("moonshotai/kimi-latest", BIG)], id="case"),
    pytest.param("Kimi-K3", [("m/kimi-k3-mini", SMALL), ("m/kimi-k3", BIG)], id="case-longer-sibling-listed-first"),
    pytest.param("~M/Kimi-K3-Pro", [("m/kimi-k3", SMALL), ("m/kimi-k3-pro", BIG)], id="tilde-case-and-sibling"),
])
def test_listed_model_gets_its_own_window(monkeypatch, model, rows):
    _serve(monkeypatch, *rows)
    assert mm._resolve_endpoint_context_length(model, BASE_URL) == BIG


def test_missing_length_is_not_borrowed_from_a_shorter_name(monkeypatch):
    """The endpoint lists the model without a length: later sources must get their turn."""
    _serve(monkeypatch, ("m/kimi-k3", SMALL), ("m/kimi-k3-pro", None))
    assert mm._resolve_endpoint_context_length("~m/kimi-k3-pro", BASE_URL) is None


@pytest.mark.parametrize(("model", "rows", "expected"), [
    pytest.param("kimi-k3", [("m/kimi-k3-mini", SMALL), ("m/kimi-k3", BIG)], BIG, id="longer-sibling-listed-first"),
    pytest.param("claude-x-5", [("claude-x-5-20260101", BIG), ("claude-x", SMALL)], BIG, id="dated-name-listed-first"),
    pytest.param("x/gpt-4", [("openai/gpt-4o", SMALL), ("z/q", SMALL)], None, id="unlisted-model-with-vendor"),
    pytest.param("~moonshotai/kimi-latest", [("moonshotai/kimi-k3", BIG), ("a/b", SMALL)], None, id="unlisted-alias"),
])
def test_matches_that_already_worked_stay_the_same(monkeypatch, model, rows, expected):
    _serve(monkeypatch, *rows)
    assert mm._resolve_endpoint_context_length(model, BASE_URL) == expected


def test_custom_endpoint_session_uses_the_matched_window(monkeypatch):
    """The corrected entry is what a session on a custom endpoint gets as its window."""
    _serve(monkeypatch, ("m/kimi-k3", SMALL), ("m/kimi-k3-pro", BIG))
    assert mm.get_model_context_length("~m/kimi-k3-pro", base_url=BASE_URL, api_key="test-key") == BIG
