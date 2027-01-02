"""Endpoint-advertised reasoning efforts for custom providers (the shape a self-hosted gateway
like llama-swap publishes): the gateway's own ``/v1/models`` (``reasoning.supported_efforts``) is
the authority for the levels Hermes sends and offers on that endpoint. Synthetic model names only.

Contract under test:
  (a) a published list clamps the request wire and narrows the offered levels;
  (b) ``none`` is offered and sent only when published; a disable on a list without it sends the
      weakest published level (the chat wire's correction), and a graded ask on a none-only
      vocabulary sends ``none``;
  (c) absent, unlisted or malformed publication falls back to today's full set;
  (d) the user's declaration outranks the publication, and known provider hosts never consult it;
  (e) the hot-path read is cache-only: unresolved credentials and a cold cache both answer ``()``
      and queue one background fetch, and the foreground never loads the config backend —
      unresolved is not keyless, one account's catalog never answers another's lookup, an
      expired resolution never masks its own still-fresh catalog, and a rotated config retires
      the prior credential slot.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from agent import model_metadata as mm
from agent import model_metadata_auth as auth
from agent import model_metadata_reasoning as mer
from agent.model_metadata_memo_keys import endpoint_memo_key
from agent.reasoning_effort import (
    OPENAI_COMPAT_WIRE_EFFORTS,
    endpoint_advertised_efforts,
    explicit_route_efforts,
    offered_effort_levels,
    route_supported_efforts,
)
from hermes_constants import get_hermes_home

BASE_URL = "http://127.0.0.1:8099/v1"
MODEL = "Template-Restricted"


@pytest.fixture(autouse=True)
def _clean_endpoint_caches():
    """The memo dicts, the once-per-process guards and the credential resolution are module state;
    each test starts cold."""
    def _clear() -> None:
        mm._endpoint_model_metadata_cache.clear()
        mm._endpoint_model_metadata_cache_time.clear()
        mer._endpoint_reasoning_warming.clear()
        auth._resolved.clear()

    _clear()
    yield
    _clear()


def _resolve_as(normalized: str, credential: str, *, age: float = 0.0) -> None:
    """Record the in-memory credential resolution answering with *credential* (``""`` = keyless)."""
    auth._resolved[(str(get_hermes_home()), normalized.strip().rstrip("/"))] = (
        time.monotonic() - age, None, credential, {})


def _seed(models: dict[str, list[str] | None], base_url: str = BASE_URL, credential: str = "",
          *, resolve: bool = True) -> None:
    """Publish one endpoint catalog into the process memo under one credential slot, exactly as a
    completed fetch would, and record the resolution the isolated home's config makes."""
    normalized = mm._normalize_base_url(base_url)
    cache = {
        model_id: {"name": model_id, **({"reasoning_efforts": efforts} if efforts else {})}
        for model_id, efforts in models.items()
    }
    mm._remember_endpoint_models(endpoint_memo_key(normalized, credential), cache)
    if resolve:
        if credential:
            _resolve_as(normalized, credential)
        else:
            auth._resolve(normalized)


def _wired_effort(reasoning_config, model: str = MODEL):
    """The ``reasoning_effort`` the chat-completions wire carries: profile default → entry clamp →
    profile wire emission."""
    from agent.transports.chat_completions import ChatCompletionsTransport
    from providers import get_provider_profile

    profile = get_provider_profile("custom")
    config = profile.default_reasoning_config(model) if reasoning_config is None else reasoning_config
    kwargs = ChatCompletionsTransport().build_kwargs(
        model,
        [{"role": "user", "content": "hi"}],
        tools=None,
        provider_profile=profile,
        reasoning_config=config,
        base_url=BASE_URL,
    )
    return kwargs.get("reasoning_effort")


def _declare(reasoning_efforts: str) -> None:
    """A per-model ``reasoning_efforts`` declaration in the isolated home's config."""
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "providers:\n  gateway-local:\n"
        f"    base_url: {BASE_URL}\n    models:\n      {MODEL}:\n        reasoning_efforts: {reasoning_efforts}\n"
    )


def _responses_wire(reasoning_config: dict, model: str = MODEL) -> dict:
    """The outgoing Responses kwargs for a custom route carrying *reasoning_config*."""
    from agent.transports import get_transport

    return get_transport("codex_responses").build_kwargs(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        provider="custom",
        base_url=BASE_URL,
        reasoning_config=reasoning_config,
    )


# (a) publication → entry retention → wire clamp


def test_the_entry_cache_records_only_published_lists():
    """Silent and malformed shapes drop the key, which the keyless fallback readers rely on."""
    payload = {"data": [
        {"id": "Published", "supported_parameters": ["reasoning", "reasoning_effort"],
         "reasoning": {"mandatory": False, "supported_efforts": ["low", "high", "max"]}},
        {"id": "Off-Only", "supported_parameters": ["reasoning"], "reasoning": {"supported_efforts": ["none"]}},
        {"id": "No-Reasoning-Param", "supported_parameters": ["tools"]},
        {"id": "Empty-List", "supported_parameters": ["reasoning"], "reasoning": {"supported_efforts": []}},
        {"id": "Malformed-Params", "supported_parameters": "reasoning"},
        {"id": "No-Reasoning-Object", "supported_parameters": ["reasoning"]},
    ]}
    cache = mm._parse_models_payload(payload)
    assert cache["Published"]["reasoning_efforts"] == ["low", "high", "max"]
    assert cache["Off-Only"]["reasoning_efforts"] == ["none"]
    for silent in ("No-Reasoning-Param", "Empty-List", "Malformed-Params", "No-Reasoning-Object"):
        assert "reasoning_efforts" not in cache[silent], silent


def test_published_levels_clamp_the_request_wire():
    """The unset default and an above-floor ask both land inside the published list."""
    _seed({MODEL: ["low", "high", "max"]})
    assert _wired_effort(None) == "low"
    assert _wired_effort({"enabled": True, "effort": "medium"}) == "low"
    assert _wired_effort({"enabled": True, "effort": "high"}) == "high"
    assert _wired_effort({"enabled": True, "effort": "max"}) == "max"


def test_a_publication_outside_the_wire_vocabulary_never_reaches_the_clamp():
    """A publication is normalized like a declaration: internal and bespoke names never pass."""
    _seed({"Hygiene": ["low", "ultra", "medium-ish"]})
    assert endpoint_advertised_efforts("Hygiene", BASE_URL) == ("low",)


# (b) none semantics: disable floors, none-only publications never send a graded level


def test_a_disable_on_a_list_without_none_sends_its_floor():
    """The transport owns the emitted kwargs: both disable shapes go out at the floor."""
    _seed({MODEL: ["low", "high", "max"]})
    assert _wired_effort({"enabled": False}) == "low"
    assert _wired_effort({"enabled": False, "effort": "high"}) == "low"


def test_a_none_only_publication_sends_none_never_a_graded_level():
    """The shared clamp passes a graded ask through a none-only set verbatim, so the wire pins it."""
    _seed({MODEL: ["none"]})
    assert _wired_effort(None) == "none"
    assert _wired_effort({"enabled": True, "effort": "medium"}) == "none"
    assert _wired_effort({"enabled": True, "effort": "high"}) == "none"
    assert _wired_effort({"enabled": False}) == "none"


def test_a_published_none_keeps_thinking_off_working():
    """The floor correction stays off when the vocabulary carries ``none`` (its guard boundary)."""
    _seed({MODEL: ["none", "low"]})
    assert _wired_effort({"enabled": False}) == "none"


# menus


def test_menus_offer_exactly_the_publication_and_hide_an_unpublished_none():
    _seed({MODEL: ["low", "high", "max"], "Off-Route": ["none", "low"]})
    assert offered_effort_levels("custom", MODEL, BASE_URL) == ("low", "high", "max")
    assert offered_effort_levels("custom", "Off-Route", BASE_URL) == ("none", "low")


def test_the_model_picker_reads_each_endpoint_once_however_many_models_it_lists(monkeypatch):
    from hermes_cli import inventory

    reads: list[str] = []
    real = mm._is_known_provider_base_url
    monkeypatch.setattr(mm, "_is_known_provider_base_url", lambda url: reads.append(url) or real(url))
    models = [MODEL, *(f"Plain-{i}" for i in range(20))]
    _seed({MODEL: ["low", "high"], **dict.fromkeys(models[1:])})
    rows = [{"slug": "gateway-local", "models": models, "api_url": BASE_URL}]
    inventory._apply_capabilities(rows, metadata_config={})

    assert reads == [BASE_URL]
    assert {m: c["reasoning_efforts"] for m, c in rows[0]["capabilities"].items() if "reasoning_efforts" in c} \
        == {MODEL: ["low", "high"]}


# (c)(d) fallbacks, precedence, host gate


def test_an_unpublished_model_falls_back_to_the_full_set():
    _seed({"Listed-Only": ["low"]})
    assert endpoint_advertised_efforts(MODEL, BASE_URL) == ()
    assert route_supported_efforts("custom", MODEL, "chat_completions", BASE_URL) == OPENAI_COMPAT_WIRE_EFFORTS


def test_the_user_declaration_outranks_the_publication():
    _declare("[medium, high]")
    _seed({MODEL: ["low", "high", "max"]})
    assert explicit_route_efforts("gateway-local", MODEL, BASE_URL) == ("none", "medium", "high")


def test_a_declared_none_only_vocabulary_sends_none_for_a_graded_ask():
    """The declaration path gets the same correction as the publication path."""
    _declare("[none]")
    assert _wired_effort({"enabled": True, "effort": "medium"}) == "none"


def test_known_provider_hosts_keep_their_own_machinery():
    """Aggregator hosts under-report the levels a route serves, so they never consult the publication."""
    _seed({MODEL: ["low"]}, base_url="https://openrouter.ai/api/v1")
    _seed({MODEL: ["low"]}, base_url="https://inference-api.nousresearch.com/api/v1")
    assert endpoint_advertised_efforts(MODEL, "https://openrouter.ai/api/v1") == ()
    assert endpoint_advertised_efforts(MODEL, "https://inference-api.nousresearch.com/api/v1") == ()


# (e) cache-only hot path


def test_one_models_response_warms_the_publication_off_the_hot_path(monkeypatch):
    """The whole cache-read transition through the external boundary: the cold turn answers the
    caller's fallback while exactly one background fetch runs (the synthetic /models response holds
    a gate only the main thread opens, so a foreground that waited would hang), the publication
    lands in the memo, and later reads are served from it without another request."""
    import contextlib

    calls: list[str] = []
    gate, fetched = threading.Event(), threading.Event()

    class _Response:
        status_code = 200

        def raise_for_status(self) -> None: pass

        def read(self) -> None: pass

        def json(self) -> dict:
            return {"data": [{"id": MODEL,
                              "supported_parameters": ["reasoning", "reasoning_effort"],
                              "reasoning": {"supported_efforts": ["low", "high"]}}]}

    @contextlib.contextmanager
    def _stream(url, **kwargs):
        calls.append(url)
        fetched.set()
        gate.wait()
        yield _Response()

    monkeypatch.setattr(mm.model_metadata_http, "stream", _stream)
    monkeypatch.setattr(mm, "detect_local_server_type", lambda base_url, api_key="": "openai-compatible")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)  # let the queued warm run

    from tests.waiting import wait_until

    assert endpoint_advertised_efforts(MODEL, BASE_URL) == ()  # the cold turn falls back
    assert fetched.wait(5)                                     # exactly one fetch, off-thread
    gate.set()
    assert wait_until(lambda: endpoint_advertised_efforts(MODEL, BASE_URL) == ("low", "high"), timeout=5)
    assert len(calls) == 1                                     # warm reads never refetch


def test_a_cold_read_never_touches_the_config_backend(monkeypatch):
    """Unresolved is not keyless, and the blocking config reads (load_config, cache version) never
    happen on the foreground: only the bounded published-version seam does."""

    def _boom(*args, **kwargs):
        raise RuntimeError("config backend outage")

    monkeypatch.setattr(auth, "load_config", _boom)
    monkeypatch.setattr(auth, "config_cache_version_or_none", _boom)
    _seed({MODEL: ["low", "high"]}, resolve=False)
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) is None
    assert endpoint_advertised_efforts(MODEL, BASE_URL) == ()
    _resolve_as(mm._normalize_base_url(BASE_URL), "")
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low", "high"]


def test_two_accounts_on_one_endpoint_never_share_a_catalog():
    """One account's catalog never answers another's lookup, and a re-resolution switches the
    answer to the newly resolved account."""
    normalized = mm._normalize_base_url(BASE_URL)
    _seed({MODEL: ["low"]})                            # keyless catalog, keyless resolution
    _seed({MODEL: ["high"]}, credential="acct-key")    # the configured account's own catalog
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["high"]
    _resolve_as(normalized, "")
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low"]


def test_the_no_key_placeholder_reads_the_catalog_its_own_fetch_stored():
    """``no-key-required`` is the keyless identity to the fetch, so the reader must look there too."""
    normalized = mm._normalize_base_url(BASE_URL)
    cache = {MODEL: {"name": MODEL, "reasoning_efforts": ["low"]}}
    mm._remember_endpoint_models(auth.probe_memo_key(normalized, "no-key-required"), cache)
    _resolve_as(normalized, "no-key-required")
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low"]


def test_a_live_credential_source_reads_the_keyless_slot(monkeypatch):
    """A key_cmd/Entra-owned endpoint probes keyless beside any saved key, so the foreground
    reads the slot the background fetch memoizes."""
    import sys
    import types

    fake = types.ModuleType("agent.auxiliary_client")
    fake._runtime_main_value = lambda name: (lambda: "tok") if name == "api_key" else BASE_URL
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake)
    _seed({MODEL: ["low"]})                            # keyless catalog, keyless resolution
    _seed({MODEL: ["high"]}, credential="acct-key")    # the saved key's own catalog
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low"]


def test_an_expired_catalog_never_answers():
    """The catalog memo's TTL is the reader's: an expired publication answers nothing until the
    background fetch refreshes it — a stale vocabulary never outlives its window."""
    _seed({MODEL: ["high"]})
    slot = endpoint_memo_key(mm._normalize_base_url(BASE_URL), "")
    mm._endpoint_model_metadata_cache_time[slot] = time.time() - mm._ENDPOINT_MODEL_CACHE_TTL - 1
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) is None


def test_rotation_retires_the_prior_slot_while_pure_age_keeps_answering(monkeypatch):
    """A rotated config never answers from the prior credential slot — even inside the auth TTL —
    while an ordinary age-out keeps the still-fresh same-account catalog answering until the
    off-thread refresh re-resolves under the current config."""
    normalized = mm._normalize_base_url(BASE_URL)
    _seed({MODEL: ["high"]}, credential="acct-key")     # resolves acct-key under version None
    monkeypatch.setattr(auth, "config_published_version_or_none", lambda path: ("v2",))
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) is None   # rotated before TTL
    monkeypatch.setattr(auth, "config_published_version_or_none", lambda path: None)
    _resolve_as(normalized, "acct-key", age=61.0)                          # aged out, unchanged
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["high"]


def test_a_cold_remote_version_never_boots_on_the_foreground(monkeypatch):
    """The rotation seam reads the published version without initializing: a cold remote raises
    instead of paying a synchronous GET, so the foreground retires the prior account's slot (the
    queued warm boots and re-resolves off-thread) and never blocks on remote version I/O."""
    import hermes_cli.config_backend as backend_mod

    boots: list[object] = []

    class _ColdRemote:
        def published_version(self, home):
            raise backend_mod.ConfigBackendUnavailable("remote config not booted")

        def version(self, home):
            boots.append(home)
            return ("booted",)

    monkeypatch.setattr(backend_mod, "get_config_backend", lambda: _ColdRemote())
    _seed({MODEL: ["high"]}, credential="acct-key")   # fresh resolution + fresh catalog
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) is None  # unknown version: the prior slot does not answer
    assert boots == []                                 # the foreground never booted or read the remote


def test_a_later_turn_still_answers_while_only_the_auth_has_aged_out(monkeypatch):
    """The auth resolution's 60 s window expires before the catalog's 300 s one: a later turn is
    still answered from the fresh catalog under the last positively resolved account while one
    off-thread refresh re-resolves — an expired credential never resends an unsupported effort."""
    from tests.waiting import wait_until

    calls: list[str] = []
    monkeypatch.setattr(mm, "fetch_endpoint_model_metadata",
                        lambda base_url, api_key="", force_refresh=False: calls.append(base_url) or {})
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    _seed({MODEL: ["low", "high"]}, resolve=False)
    _resolve_as(mm._normalize_base_url(BASE_URL), "", age=61.0)  # resolution aged out; catalog fresh
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low", "high"]
    assert wait_until(lambda: calls, timeout=5)                  # the expired auth refreshed off-thread


def test_responses_reads_the_publication_and_the_none_only_vocabulary():
    """Both custom route shapes speak the publication on the outgoing Responses wire."""
    _seed({MODEL: ["low", "high", "max"], "Off-Only": ["none"]})
    assert _responses_wire({"enabled": True, "effort": "medium"})["reasoning"]["effort"] == "low"
    assert _responses_wire({"enabled": True, "effort": "medium"}, "Off-Only")["reasoning"]["effort"] == "none"
    assert "reasoning" not in _responses_wire({"enabled": False})
    assert _responses_wire({"enabled": False}, "Off-Only")["reasoning"]["effort"] == "none"


def test_responses_keeps_the_user_declaration_above_the_publication():
    """The codex path's existing declaration priority is untouched: the publication only fires
    where the declaration is empty."""
    _declare("[medium, high]")
    _seed({MODEL: ["low", "high", "max"]})
    assert _responses_wire({"enabled": True, "effort": "medium"})["reasoning"]["effort"] == "medium"
