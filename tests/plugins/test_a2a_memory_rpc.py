"""ADR-002 memory stream: ``hermes.memory.search`` (``plugins/platforms/a2a/memory_rpc.py``).

Hermetic: no ClawMem, no gateway, no network beyond a loopback fake. The fake answers the exact
shape ClawMem v0.11.0 serves (captured live): ``GET /collections`` →
``{"count": 9, "collections": [{"name", "path", "pattern", "documents", ...}]}`` and
``POST /retrieve`` → ``{"query", "mode", "count", "results": [{"docid", "path", "title", "score",
"contentType", "snippet"}]}`` where ``path`` is ``<collection>/<relative path>`` and ``score`` is a
string. The load-bearing detail those probes turned up: **an unknown collection answers HTTP 200
with ``count: 0``**, identical to "no matches", which is why the not-indexed verdict needs the
read-only ``/collections`` probe and must never be inferred from an empty result set.
"""

from __future__ import annotations

import json
import threading
import time
import types
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import pytest

from plugins.platforms.a2a import memory_rpc, protocol
from plugins.platforms.a2a.memory_rpc import (
    Caps,
    ClawMemBackend,
    FilesBackend,
    Hit,
    NotIndexed,
    handle,
)

TOKEN = "fixture-token-not-real"
COLLECTION = "hermes-memories"


# ---------------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def _clean_collection_memo():
    """The ``GET /collections`` memo is process-wide: never carry it between tests."""
    memory_rpc.reset_collection_cache()
    yield
    memory_rpc.reset_collection_cache()


class FakeGrants:
    """``adapter._grants``: a grant view over ``_agents`` (ADR-002 §2)."""

    def __init__(self, allowed: set[str], *, boom: bool = False, not_a_mapping: bool = False) -> None:
        self.allowed = set(allowed)
        self.boom = boom
        self.not_a_mapping = not_a_mapping
        self.calls: list[tuple[str, list[str]]] = []

    def view(self, identity: str, agents: dict[str, dict]) -> Any:
        self.calls.append((identity, sorted(agents)))
        if self.boom:
            raise RuntimeError("grants backend down")
        if self.not_a_mapping:
            return ["apollo"]
        return {slug: entry for slug, entry in agents.items() if slug in self.allowed}

    def is_granted(self, identity: str, slug: str) -> bool:
        return slug in self.allowed


class FakeAdapter:
    """The only surface ``memory_rpc`` needs: ``_agents``, optional ``_grants``, ``config.extra``."""

    def __init__(self, agents: dict[str, dict], *, grants: Optional[FakeGrants] = None,
                 memory: Optional[dict] = None) -> None:
        self._agents = agents
        if grants is not None:
            self._grants = grants
        self.config = types.SimpleNamespace(extra={"memory": dict(memory or {})})

    @property
    def served(self) -> list[str]:
        return sorted(self._agents)


def _agents(*slugs: str, root: bool = True) -> dict[str, dict]:
    """Served agents the way ``A2AAdapter._load_served_agents`` shapes them.

    The root route (``""``, slug ``default``) is present on every real adapter, so it is here by
    default; the tests that enumerate a scope exactly drop it so the expectation stays one line.
    """
    out: dict[str, dict] = {}
    if root:
        out[""] = {"slug": "", "path": "", "profile": "default", "local": True}
    for slug in slugs:
        out[slug] = {"slug": slug, "path": f"/{slug}/", "profile": slug, "local": True}
    return out


def _hits(slug: str, count: int, *, chars: int = 20) -> list[Hit]:
    return [Hit(agent=slug, source="memory_md", document=f"doc{index}.md",
                title=f"doc{index}", snippet=f"{slug} memory {index} " + "x" * chars,
                score=10.0 - index) for index in range(count)]


class ScriptedBackend:
    """A backend that answers from a script — records the query, optionally stalls or raises."""

    def __init__(self, hits: Optional[list[Hit]] = None, *, delay: float = 0.0,
                 raises: Optional[BaseException] = None) -> None:
        self.hits = list(hits or [])
        self.delay = delay
        self.raises = raises
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, limit: int) -> list[Hit]:
        self.queries.append((query, limit))
        if self.delay:
            time.sleep(self.delay)
        if self.raises is not None:
            raise self.raises
        return self.hits[:limit]


@pytest.fixture
def registry(monkeypatch) -> dict[str, Any]:
    """``slug -> backend`` the patched ``_backend_for`` resolves; a value that is an Exception raises."""
    backends: dict[str, Any] = {}

    def fake_backend_for(slug: str, agent: dict, caps: Caps) -> Any:
        target = backends.get(slug)
        if isinstance(target, BaseException):
            raise target
        return target

    monkeypatch.setattr(memory_rpc, "_backend_for", fake_backend_for)
    return backends


def _result(response: dict) -> dict:
    assert "error" not in response, response
    return response["result"]


def _error(response: dict) -> dict:
    assert "result" not in response, response
    return response["error"]


# ---------------------------------------------------------------------------- contract: errors


def test_params_must_be_an_object(registry):
    response = handle(FakeAdapter(_agents()), "1", ["query"], peer="peer-a")
    assert _error(response)["code"] == protocol.ERR_INVALID_PARAMS


@pytest.mark.parametrize("params", [
    {},
    {"query": ""},
    {"query": "   "},
    {"query": None},
    {"query": 42},
])
def test_query_is_required(registry, params):
    response = handle(FakeAdapter(_agents()), "1", params, peer="peer-a")
    assert _error(response)["code"] == protocol.ERR_INVALID_PARAMS
    assert "query" in _error(response)["message"]


def test_query_is_bounded_at_1000_characters(registry):
    adapter = FakeAdapter(_agents())
    assert _error(handle(adapter, "1", {"query": "x" * 1001}, peer="p"))["code"] == -32602
    # Exactly at the bound is fine: the limit is inclusive, and it is measured after strip().
    registry["default"] = ScriptedBackend(_hits("default", 1))
    assert _result(handle(adapter, "2", {"query": "x" * 1000}, peer="p"))["count"] == 1


@pytest.mark.parametrize("limit", [0, 21, -1, "many", [5], {"limit": 5}, True])
def test_limit_must_be_an_integer_within_1_and_20(registry, limit):
    response = handle(FakeAdapter(_agents()), "1", {"query": "gateway", "limit": limit}, peer="p")
    assert _error(response)["code"] == protocol.ERR_INVALID_PARAMS


@pytest.mark.parametrize("limit", [1, 20, "7", 5.0])
def test_limit_accepts_the_documented_range(registry, limit):
    registry["default"] = ScriptedBackend(_hits("default", 20))
    result = _result(handle(FakeAdapter(_agents()), "1", {"query": "gateway", "limit": limit},
                            peer="p"))
    assert result["count"] <= int(limit)


def test_nine_agents_is_a_validation_error(registry):
    """The ADR's case: nine slugs against the default ``max_agents`` of 8."""
    slugs = [f"a{index}" for index in range(8)]
    response = handle(FakeAdapter(_agents(*slugs)), "1",
                      {"query": "x", "agents": ["default", *slugs]}, peer="p")
    assert _error(response)["code"] == protocol.ERR_INVALID_PARAMS
    assert "max 8" in _error(response)["message"]


def test_max_agents_can_be_lowered(registry):
    adapter = FakeAdapter(_agents("a", "b", "c"), memory={"max_agents": 2})
    response = handle(adapter, "1", {"query": "x", "agents": ["default", "a", "b"]}, peer="p")
    assert "max 2" in _error(response)["message"]


def test_agents_must_be_slugs(registry):
    response = handle(FakeAdapter(_agents()), "1", {"query": "x", "agents": [1]}, peer="p")
    assert _error(response)["code"] == protocol.ERR_INVALID_PARAMS


def test_unknown_agent_answers_minus_32001(registry):
    response = handle(FakeAdapter(_agents("apollo")), "1",
                      {"query": "x", "agents": ["athena"]}, peer="p")
    assert _error(response)["code"] == protocol.ERR_TASK_NOT_FOUND
    assert _error(response)["message"] == "agent not found"


def test_ungranted_agent_answers_exactly_like_an_unknown_one(registry):
    """A peer must not learn that a slug exists but is out of reach (ADR-002 §3)."""
    adapter = FakeAdapter(_agents("apollo", "athena"), grants=FakeGrants({"apollo"}))
    ungranted = handle(adapter, "1", {"query": "x", "agents": ["athena"]}, peer="p")
    unknown = handle(adapter, "2", {"query": "x", "agents": ["nope"]}, peer="p")
    assert _error(ungranted) == _error(unknown)


# ---------------------------------------------------------------------------- contract: scope


def test_scope_defaults_to_every_granted_agent(registry):
    adapter = FakeAdapter(_agents("apollo", "athena"), grants=FakeGrants({"apollo", "athena"}))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1))
    registry["athena"] = ScriptedBackend(_hits("athena", 1))
    result = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    assert result["agents_searched"] == ["apollo", "athena"]
    assert [hit["agent"] for hit in result["results"]] == ["apollo", "athena"]


def test_pre_grants_build_serves_every_served_agent(registry):
    """No ``_grants`` attribute = the pre-grants build: reachability is the token, as before."""
    adapter = FakeAdapter(_agents("apollo"))
    assert not hasattr(adapter, "_grants")
    registry["default"] = ScriptedBackend(_hits("default", 1))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1))
    result = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    assert result["agents_searched"] == ["apollo", "default"]


def test_grant_view_that_fails_fails_closed_with_an_error_not_an_empty_result(registry):
    adapter = FakeAdapter(_agents("apollo"), grants=FakeGrants({"apollo"}, boom=True))
    response = handle(adapter, "1", {"query": "grants"}, peer="p")
    assert _error(response)["code"] == -32603  # not a result with zero hits


def test_grant_view_that_is_not_a_mapping_fails_closed(registry):
    adapter = FakeAdapter(_agents("apollo"), grants=FakeGrants({"apollo"}, not_a_mapping=True))
    assert _error(handle(adapter, "1", {"query": "grants"}, peer="p"))["code"] == -32603


def test_unrequested_agents_are_never_queried(registry):
    adapter = FakeAdapter(_agents("apollo", "athena"), grants=FakeGrants({"apollo", "athena"}))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1))
    registry["athena"] = ScriptedBackend(_hits("athena", 1))
    _result(handle(adapter, "1", {"query": "grants", "agents": ["apollo"]}, peer="p"))
    assert registry["athena"].queries == []


def test_route_does_not_scope_the_search(registry):
    """Served on any granted route: ``agent`` (the route) is ignored, ``params.agents`` decides."""
    adapter = FakeAdapter(_agents("apollo"), grants=FakeGrants({"apollo"}))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1))
    result = _result(handle(adapter, "1", {"query": "grants"}, peer="p",
                            agent={"slug": "apollo", "path": "/apollo/"}))
    assert result["agents_searched"] == ["apollo"]


# ---------------------------------------------------------------------------- results & caps


def test_round_robin_merge_interleaves_agents(registry):
    adapter = FakeAdapter(_agents("apollo", "athena"),
                          grants=FakeGrants({"apollo", "athena"}))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 3))
    registry["athena"] = ScriptedBackend(_hits("athena", 3))
    result = _result(handle(adapter, "1", {"query": "grants", "limit": 2}, peer="p"))
    assert [hit["agent"] for hit in result["results"]] == ["apollo", "athena", "apollo", "athena"]
    assert result["count"] == 4 == len(result["results"])
    assert result["truncated"] is True  # a full per-agent page may hide more


def test_limit_is_per_agent(registry):
    adapter = FakeAdapter(_agents("apollo"))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 10))
    result = _result(handle(adapter, "1", {"query": "grants", "limit": 3}, peer="p"))
    assert result["count"] == 3
    assert registry["apollo"].queries == [("grants", 3)]


def test_max_results_truncates_and_flags(registry):
    adapter = FakeAdapter(_agents("apollo", "athena"), memory={"max_results": 3, "limit": 5})
    registry["apollo"] = ScriptedBackend(_hits("apollo", 5))
    registry["athena"] = ScriptedBackend(_hits("athena", 5))
    result = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    assert result["count"] == 3
    assert result["truncated"] is True


def test_max_bytes_drops_trailing_hits_and_keeps_the_payload_inside_the_budget(registry):
    adapter = FakeAdapter(_agents("apollo", "athena"), memory={"max_bytes": 2000, "limit": 5,
                                                               "snippet_chars": 600})
    registry["apollo"] = ScriptedBackend(_hits("apollo", 5, chars=600))
    registry["athena"] = ScriptedBackend(_hits("athena", 5, chars=600))
    result = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    assert result["truncated"] is True
    assert 0 < result["count"] < 10
    assert result["count"] == len(result["results"])
    assert len(json.dumps(result, ensure_ascii=False).encode()) <= 2000


def test_snippet_chars_is_applied_per_hit(registry):
    adapter = FakeAdapter(_agents("apollo"), memory={"snippet_chars": 120})
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1, chars=500))
    snippet = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))["results"][0]["snippet"]
    assert len(snippet) == 120


def test_an_empty_result_is_still_the_frozen_shape(registry):
    adapter = FakeAdapter(_agents("apollo", root=False))
    registry["apollo"] = ScriptedBackend([])
    result = _result(handle(adapter, "1", {"query": "nothing matches"}, peer="p"))
    assert result == {"query": "nothing matches", "results": [], "agents_searched": ["apollo"],
                      "count": 0, "truncated": False}


def test_query_is_echoed_trimmed_and_redacted_content_is_what_ships(registry):
    adapter = FakeAdapter(_agents("apollo"))
    # The egress scrub anchors credential patterns at a line start, so a memory file's one-fact-per-
    # line layout is exactly the shape it catches.
    hit = Hit(agent="apollo", source="memory_md", document="MEMORY.md", title="Contact",
              snippet="Mail ale@example.com\npassword=hunter2", score=2.0)
    registry["apollo"] = ScriptedBackend([hit])
    result = _result(handle(adapter, "1", {"query": "  contact  "}, peer="p"))
    assert result["query"] == "contact"
    snippet = result["results"][0]["snippet"]
    assert "ale@example.com" not in snippet
    assert "password=hunter2" not in snippet
    assert "[redacted-email]" in snippet
    # No absolute host path may appear anywhere in the payload (§3).
    assert "/home/" not in json.dumps(result)
    assert not any(hit["document"].startswith("/") for hit in result["results"])


def test_titles_are_redacted_and_bounded(registry):
    adapter = FakeAdapter(_agents("apollo"))
    hit = Hit(agent="apollo", source="memory_md", document="MEMORY.md",
              title="x" * 500 + " ale@example.com", snippet="body", score=1.0)
    registry["apollo"] = ScriptedBackend([hit])
    title = _result(handle(adapter, "1", {"query": "x"}, peer="p"))["results"][0]["title"]
    assert len(title) <= memory_rpc.TITLE_CHARS
    assert "ale@example.com" not in title


# ---------------------------------------------------------------------------- degradation


def test_not_indexed_agent_is_absent_from_agents_searched(registry):
    adapter = FakeAdapter(_agents("apollo", "athena", root=False))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1))
    registry["athena"] = ScriptedBackend(raises=NotIndexed("athena: no collection"))
    result = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    assert result["agents_searched"] == ["apollo"]
    assert result["count"] == 1
    assert "status" not in result["results"][0]  # the frozen hit shape is untouched


def test_not_indexed_is_logged_counted_and_audited(registry, caplog):
    adapter = FakeAdapter(_agents("apollo", root=False))
    registry["apollo"] = ScriptedBackend(raises=NotIndexed("apollo: not indexed"))
    before = memory_rpc.stats["not_indexed"]
    with caplog.at_level("WARNING"):
        result = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    assert result["agents_searched"] == [] and result["count"] == 0
    assert memory_rpc.stats["not_indexed"] == before + 1
    assert "not indexed" in caplog.text
    audit = _audit_lines()
    assert "not_indexed=apollo" in audit[-1]["summary"]


def test_a_failing_backend_contributes_nothing_and_does_not_break_the_call(registry):
    adapter = FakeAdapter(_agents("apollo", "athena", root=False))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1))
    registry["athena"] = ScriptedBackend(raises=RuntimeError("socket exploded"))
    result = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    assert result["count"] == 1
    assert result["agents_searched"] == ["apollo", "athena"]


def test_a_backend_factory_that_raises_is_counted_not_fatal(registry):
    adapter = FakeAdapter(_agents("apollo", "athena", root=False))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1))
    registry["athena"] = ValueError("no home")
    result = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    assert result["count"] == 1


def test_a_slow_backend_is_abandoned_at_the_total_budget(registry):
    adapter = FakeAdapter(_agents("apollo", "athena", root=False),
                          memory={"total_timeout": 0.4, "timeout": 0.4})
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1))
    registry["athena"] = ScriptedBackend(_hits("athena", 3), delay=1.5)
    started = time.monotonic()
    result = _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    elapsed = time.monotonic() - started
    assert elapsed < 1.0, f"the call outlived its budget: {elapsed:.2f}s"
    # A timed-out backend was still searched (it answered nothing), so it stays listed (§3).
    assert result["agents_searched"] == ["apollo", "athena"]
    assert result["count"] == 1


def test_handle_never_raises_even_when_the_adapter_explodes(registry):
    class Broken:
        config = types.SimpleNamespace(extra={})

        @property
        def _agents(self):
            raise RuntimeError("adapter is broken")

    response = handle(Broken(), "1", {"query": "grants"}, peer="p")
    assert _error(response)["code"] == -32603


# ---------------------------------------------------------------------------- audit & metrics


def _audit_lines() -> list[dict]:
    from hermes_constants import get_hermes_home
    path = Path(get_hermes_home()) / "a2a_audit.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_one_audit_line_per_search_with_identity_agents_and_count(registry):
    adapter = FakeAdapter(_agents("apollo"))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 2))
    _result(handle(adapter, "1", {"query": "grants"}, peer="alice"))
    audit = _audit_lines()
    assert len(audit) == 1
    line = audit[0]
    assert line["direction"] == "memory-search"
    assert line["peer"] == "alice"
    assert "agents=apollo" in line["summary"]
    assert "hits=2" in line["summary"]
    assert "truncated=false" in line["summary"]


def test_the_audit_line_carries_the_query_redacted(registry):
    adapter = FakeAdapter(_agents("apollo"))
    registry["apollo"] = ScriptedBackend([])
    _result(handle(adapter, "1", {"query": "mail ale@example.com about grants"}, peer="alice"))
    summary = _audit_lines()[-1]["summary"]
    assert "ale@example.com" not in summary
    assert "[redacted-email]" in summary


def test_metric_counters_are_invisible_on_a_build_without_them(registry, monkeypatch):
    """The ``a2a_memory_*`` counters belong to the grants stream: where they are absent, a no-op.

    This build *has* them (the grants stream owns ``protocol.Metrics._COUNTERS``), so the
    pre-grants build is simulated at the only surface ``_bump`` reads: the metrics object.
    """
    adapter = FakeAdapter(_agents("apollo"))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 1))
    for name in ("a2a_memory_searches_total", "a2a_memory_search_errors_total",
                 "a2a_memory_search_truncated_total"):
        monkeypatch.delattr(protocol.metrics, name, raising=False)
    assert not hasattr(protocol.metrics, "a2a_memory_searches_total")
    assert _result(handle(adapter, "1", {"query": "grants"}, peer="p"))["count"] == 1
    # Still absent after the call: the search reported nothing and invented nothing, and
    # ``_bump_peer`` did not create the per-peer entry it does not own.
    assert not hasattr(protocol.metrics, "a2a_memory_searches_total")
    assert "p" not in protocol.metrics.per_peer


def test_metric_counters_are_incremented_when_the_build_has_them(registry, monkeypatch):
    adapter = FakeAdapter(_agents("apollo"), grants=FakeGrants({"apollo"}))
    registry["apollo"] = ScriptedBackend(_hits("apollo", 2))
    names = ("a2a_memory_searches_total", "a2a_memory_search_errors_total",
             "a2a_memory_search_truncated_total")
    for name in names:
        monkeypatch.setattr(protocol.metrics, name, 0, raising=False)
    monkeypatch.setattr(protocol.metrics, "per_peer",
                        {"p": {"searches": 0, "hits": 0, "denied": 0, "errors": 0}},
                        raising=False)
    _result(handle(adapter, "1", {"query": "grants"}, peer="p"))
    assert protocol.metrics.a2a_memory_searches_total == 1
    assert protocol.metrics.a2a_memory_search_errors_total == 0
    assert protocol.metrics.per_peer["p"]["searches"] == 1
    assert protocol.metrics.per_peer["p"]["hits"] == 2


# ---------------------------------------------------------------------------- files backend


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_files_backend_reads_the_holder_documents_only(tmp_path):
    home = tmp_path / "profile"
    _write(home / "memories" / "MEMORY.md",
           "# Gateway facts\ngateway runs on 3040\ngateway health is /health\ngateway restarts\n")
    _write(home / "memories" / "USER.md", "# User\nprefers concise answers\n")
    _write(home / "memories" / "kanban.md", "# Kanban notes\none gateway card\n")
    _write(home / "memories" / "nested" / "deep.md", "# Deep\ngateway gateway gateway\n")
    _write(home / "outside.md", "# Outside\ngateway gateway gateway\n")
    _write(home / "memories" / "notes.txt", "gateway gateway gateway\n")

    hits = FilesBackend("default", home).search("gateway", 10)
    documents = [hit.document for hit in hits]
    assert documents[0] == "MEMORY.md"          # most hits and a matching heading
    assert set(documents) == {"MEMORY.md", "kanban.md"}
    assert "outside.md" not in documents         # never outside memories/
    assert "nested/deep.md" not in documents     # holder documents are siblings, not a tree
    assert hits[0].source == "memory_md"
    assert {hit.source for hit in hits[1:]} == {"memories_file"}
    assert all("/" not in hit.document for hit in hits)


def test_files_backend_reports_user_md_with_its_own_source(tmp_path):
    home = tmp_path / "profile"
    _write(home / "memories" / "USER.md", "# User\ntimezone is UTC\ntimezone matters\n")
    hits = FilesBackend("default", home).search("timezone", 5)
    assert [(hit.document, hit.source) for hit in hits] == [("USER.md", "user_md")]


def test_files_backend_uses_the_first_heading_as_the_title(tmp_path):
    home = tmp_path / "profile"
    _write(home / "memories" / "MEMORY.md", "# Gateway facts\n- gateway runs on 3040\n")
    title = FilesBackend("default", home).search("gateway", 5)[0].title
    assert title == "Gateway facts"


def test_files_backend_without_a_memories_directory_is_empty_not_an_error(tmp_path):
    assert FilesBackend("default", tmp_path / "missing").search("gateway", 5) == []


def test_files_backend_respects_the_limit(tmp_path):
    home = tmp_path / "profile"
    for index in range(5):
        _write(home / "memories" / f"doc{index}.md", f"# doc{index}\ngateway\n")
    hits = FilesBackend("default", home).search("gateway", 2)
    assert len(hits) == 2


def test_files_backend_snippet_starts_at_the_matching_line(tmp_path):
    home = tmp_path / "profile"
    _write(home / "memories" / "MEMORY.md", "# Facts\nunrelated\n- gateway runs on 3040\ntail\n")
    snippet = FilesBackend("default", home).search("gateway", 1)[0].snippet
    assert snippet.startswith("- gateway runs on 3040")


def test_files_backend_is_wired_for_a_profile_without_the_clawmem_provider(tmp_path, monkeypatch):
    """The backend choice comes from the profile's own config.yaml, read as a file."""
    profile_home = tmp_path / "profiles" / "default"
    _write(profile_home / "memories" / "MEMORY.md", "# Facts\ngateway runs on 3040\n")
    monkeypatch.setattr(memory_rpc, "_profile_home", lambda profile: profile_home)
    backend = memory_rpc._backend_for("default", {"profile": "default"}, Caps.resolve(None))
    assert isinstance(backend, FilesBackend)
    assert [hit.document for hit in backend.search("gateway", 5)] == ["MEMORY.md"]


def test_clawmem_provider_profile_gets_the_rest_backend_with_its_port_and_collection(
        tmp_path, monkeypatch):
    profile_home = tmp_path / "profiles" / "apollo"
    _write(profile_home / "config.yaml",
           "memory:\n  provider: clawmem\nplugins:\n  clawmem:\n    serve_port: 3030\n")
    monkeypatch.setattr(memory_rpc, "_profile_home", lambda profile: profile_home)
    backend = memory_rpc._backend_for("apollo", {"profile": "apollo"}, Caps.resolve(None))
    assert isinstance(backend, ClawMemBackend)
    assert backend.port == 3030
    assert backend.collections == ("hermes-memories-apollo",)  # never the shared collection


def test_clawmem_port_falls_back_to_the_provider_default(tmp_path, monkeypatch):
    profile_home = tmp_path / "profiles" / "apollo"
    _write(profile_home / "config.yaml", "memory:\n  provider: clawmem\n")
    monkeypatch.setattr(memory_rpc, "_profile_home", lambda profile: profile_home)
    backend = memory_rpc._backend_for("apollo", {"profile": "apollo"}, Caps.resolve(None))
    assert backend.port == memory_rpc.DEFAULT_CLAWMEM_PORT == 7438


def test_configured_collections_win_over_the_naming_convention(tmp_path, monkeypatch):
    profile_home = tmp_path / "profiles" / "apollo"
    _write(profile_home / "config.yaml",
           "memory:\n  provider: clawmem\nplugins:\n  clawmem:\n    collections:\n"
           "      - hermes-memories\n      - agent-memory\n")
    monkeypatch.setattr(memory_rpc, "_profile_home", lambda profile: profile_home)
    backend = memory_rpc._backend_for("apollo", {"profile": "apollo"}, Caps.resolve(None))
    assert backend.collections == ("hermes-memories", "agent-memory")


# ---------------------------------------------------------------------------- clawmem backend


class FakeClawMem:
    """Loopback ClawMem: the exact routes and payloads v0.11.0 serves (see the module docstring)."""

    def __init__(self, collections: Optional[list[str]] = None) -> None:
        self.collections = list(collections if collections is not None else [COLLECTION])
        self.requests: list[dict] = []
        self.results: list[dict] = []
        self.collections_status = 200
        self.retrieve_status = 200
        self.retrieve_body: Optional[dict] = None

    def payload(self) -> dict:
        entries = [{"name": name, "path": f"/tmp/{name}", "pattern": "**/*.md", "documents": 1,
                    "lastUpdated": "2026-12-13T00:00:00.000Z"} for name in self.collections]
        return {"count": len(entries), "collections": entries}


class _ClawMemHandler(BaseHTTPRequestHandler):
    @property
    def fake(self) -> FakeClawMem:
        return self.server.fake

    def log_message(self, format, *args):
        """Silence the access log."""

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        fake = self.fake
        fake.requests.append({"method": "GET", "path": self.path})
        if self.path.split("?")[0].rstrip("/") == "/collections":
            if fake.collections_status != 200:
                return self._json(fake.collections_status, {"error": "boom"})
            return self._json(200, fake.payload())
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        fake = self.fake
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        fake.requests.append({"method": "POST", "path": self.path, "body": body,
                              "auth": self.headers.get("Authorization")})
        if fake.retrieve_body is not None:
            return self._json(fake.retrieve_status, fake.retrieve_body)
        return self._json(fake.retrieve_status,
                          {"query": body.get("query"), "mode": body.get("mode"),
                           "count": len(fake.results), "results": fake.results})


@pytest.fixture
def clawmem():
    fake = FakeClawMem()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _ClawMemHandler)
    httpd.fake = fake
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield fake, httpd.server_address[1]
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _clawmem(fake_port: tuple[FakeClawMem, int], **kwargs: Any) -> ClawMemBackend:
    _fake, port = fake_port
    return ClawMemBackend("apollo", port=port, collections=kwargs.pop("collections",
                                                                     (COLLECTION,)), **kwargs)


def test_clawmem_search_always_sends_the_collection_filter(clawmem):
    fake, _port = clawmem
    fake.results = [{"docid": "abc", "path": f"{COLLECTION}/agent-home.md", "title": "agent-home",
                     "score": "0.792", "contentType": "note", "snippet": "@@ -2,4 @@\n- Path: x"}]
    hits = _clawmem(clawmem).search("hermes", 4)
    retrieve = [r for r in fake.requests if r["method"] == "POST"]
    assert [r["path"] for r in retrieve] == ["/retrieve"]
    body = retrieve[0]["body"]
    assert body["collection"] == COLLECTION      # mandatory: the isolation guarantee
    assert body["mode"] == "hybrid" and body["compact"] is True and body["limit"] == 4
    assert [hit.document for hit in hits] == ["agent-home.md"]   # collection-relative
    assert hits[0].source == "clawmem"
    assert hits[0].score == pytest.approx(0.792)


def test_clawmem_search_sends_the_bearer_token_when_the_profile_has_one(clawmem):
    fake, _ = clawmem
    _clawmem(clawmem, token=TOKEN).search("hermes", 1)
    retrieve = next(r for r in fake.requests if r["method"] == "POST")
    assert retrieve["auth"] == f"Bearer {TOKEN}"


def test_clawmem_unknown_collection_is_not_indexed_and_never_queried(clawmem):
    """The live shape: an unknown collection answers 200 with count 0 — so the probe decides."""
    fake, _ = clawmem
    fake.collections = ["memory-graduated", "obsidian-vault"]
    backend = ClawMemBackend("apollo", port=fake_port(clawmem), collections=("hermes-memories-apollo",))
    with pytest.raises(NotIndexed):
        backend.search("hermes", 3)
    assert [r["method"] for r in fake.requests] == ["GET"]     # no /retrieve at all
    assert "hermes-memories-apollo" not in json.dumps([r["path"] for r in fake.requests])


def test_clawmem_probe_failure_still_queries_the_filtered_collection(clawmem):
    fake, _ = clawmem
    fake.collections_status = 500
    fake.results = [{"path": f"{COLLECTION}/a.md", "title": "a", "score": "1.0", "snippet": "s"}]
    hits = _clawmem(clawmem).search("hermes", 2)
    assert [hit.document for hit in hits] == ["a.md"]
    assert any(r["method"] == "POST" for r in fake.requests)


def test_clawmem_collection_memo_spares_a_second_probe(clawmem):
    fake, _ = clawmem
    backend = _clawmem(clawmem)
    backend.search("hermes", 1)
    backend.search("hermes", 1)
    assert len([r for r in fake.requests if r.get("path") == "/collections"]) == 1


def test_clawmem_refusal_is_a_backend_error_not_an_exception_into_the_rpc(clawmem):
    fake, _ = clawmem
    fake.retrieve_status = 503
    fake.retrieve_body = {"error": "unavailable"}
    with pytest.raises(memory_rpc.BackendError):
        _clawmem(clawmem).search("hermes", 1)


def test_clawmem_unreachable_port_is_a_backend_error():
    backend = ClawMemBackend("apollo", port=1, collections=(COLLECTION,), timeout=0.2)
    with pytest.raises(memory_rpc.BackendError):
        backend.search("hermes", 1)


def test_clawmem_backend_without_a_collection_is_not_indexed(clawmem):
    fake, port = clawmem
    with pytest.raises(NotIndexed):
        ClawMemBackend("apollo", port=port, collections=()).search("hermes", 1)
    assert fake.requests == []


# ---------------------------------------------------------------------------- caps


def test_caps_come_from_the_platform_config():
    adapter = FakeAdapter(_agents(), memory={"limit": 9, "max_agents": 3, "snippet_chars": 100,
                                             "total_timeout": 2.5})
    caps = Caps.resolve(adapter)
    assert (caps.limit, caps.max_agents, caps.snippet_chars, caps.total_timeout) == (9, 3, 100, 2.5)


def test_caps_come_from_env_too(monkeypatch):
    monkeypatch.setenv("A2A_MEMORY_MAX_RESULTS", "7")
    monkeypatch.setenv("A2A_MEMORY_SNIPPET_CHARS", "250")
    caps = Caps.resolve(None)
    assert (caps.max_results, caps.snippet_chars) == (7, 250)


def test_caps_ignore_garbage(monkeypatch):
    monkeypatch.setenv("A2A_MEMORY_MAX_RESULTS", "not-a-number")
    monkeypatch.setenv("A2A_MEMORY_TIMEOUT", "")
    caps = Caps.resolve(FakeAdapter(_agents(), memory={"workers": "many"}))
    assert caps.max_results >= 1 and caps.timeout >= 0.2 and caps.workers >= 1


# ---------------------------------------------------------------------------- real adapter


def test_handle_against_a_real_adapter_in_process(registry):
    """The wire-up, in process: a real ``A2AAdapter`` and the real grant fallback."""
    from gateway.config import PlatformConfig
    from plugins.platforms.a2a.adapter import A2AAdapter

    adapter = A2AAdapter(PlatformConfig(enabled=True))
    root = memory_rpc._slug("")
    registry[root] = ScriptedBackend(_hits(root, 2))
    result = _result(handle(adapter, "req-1", {"query": "gateway"}, peer="default"))
    assert result["agents_searched"] == [root]
    assert result["count"] == 2
    assert result["results"][0]["agent"] == root
    # A real adapter always builds its ``GrantTable`` (the grants stream landed), so the search
    # scope *is* the grant view: the integration must neither widen nor narrow it.
    assert adapter._grants is not None
    view = adapter._grants.view("default", adapter._agents)
    assert result["agents_searched"] == sorted(memory_rpc._slug(slug) for slug in view)


def fake_port(fake_pair: tuple[FakeClawMem, int]) -> int:
    """The port of a ``clawmem`` fixture value (kept separate so tests read as one line)."""
    return fake_pair[1]
