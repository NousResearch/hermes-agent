"""F5 — capture-scoped element pagination (page / element_offset / elements_generation)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from tools.computer_use import tool as cu_tool
from tools.computer_use.backend import CaptureResult, UIElement
from tests.computer_use_fakes import NoopBackend, reset_backend


def _capture(n: int, *, ax_max_elements: int = 0) -> CaptureResult:
    return CaptureResult(mode="ax", width=800, height=600, ax_max_elements=ax_max_elements,
                         elements=[UIElement(index=i + 1, role="AXButton", label=f"b{i}") for i in range(n)],
                         app="Obsidian")


class _FakeBackend(NoopBackend):
    def __init__(self, cap):
        super().__init__()
        self._cap = cap
        self.captures = 0

    def capture(self, **kw):
        self.captures += 1
        cap = self._cap
        if isinstance(cap, list):  # sequence of captures: one per call, last one repeats
            cap = cap[min(self.captures - 1, len(cap) - 1)]
        return cap


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    cu_tool._ELEMENT_TREE_CACHE.clear()
    reset_backend()
    monkeypatch.setattr(cu_tool, "_spill_elements_to_file", lambda cap: "/tmp/fake-elements.json")
    yield
    cu_tool._ELEMENT_TREE_CACHE.clear()
    reset_backend()


def _call(args: dict, *, session_id: str = "sess-1", backend: _FakeBackend | None = None):
    with patch.object(cu_tool, "_new_backend", return_value=backend or _FakeBackend(_capture(0))):
        return json.loads(cu_tool.handle_computer_use(args, session_id=session_id))


def test_truncated_capture_distinguishes_presentation_cap_from_walk_cap():
    b = _FakeBackend(_capture(200, ax_max_elements=200))
    out = _call({"action": "capture", "mode": "ax"}, backend=b)
    assert len(out["elements"]) == cu_tool._DEFAULT_MAX_ELEMENTS
    assert out["total_elements"] == 200
    assert out["truncated_elements"] == 100
    assert out["ax_capped"] == 200
    gen = out["elements_generation"]
    assert gen
    assert "truncated to 100 of 200 elements (presentation cap)" in out["summary"]
    assert "page=2 or element_offset=100" in out["summary"]
    assert f"elements_generation={gen}" in out["summary"]
    assert "accessibility walk capped at 200 elements (computer_use.ax_max_elements)" in out["summary"]
    assert "pagination cannot recover them" in out["summary"]


def test_page_reads_spill_cache_without_a_new_capture():
    b = _FakeBackend(_capture(200, ax_max_elements=200))
    first = _call({"action": "capture", "mode": "ax"}, backend=b)
    assert b.captures == 1
    page2 = _call({"action": "capture", "page": 2}, backend=b)
    assert b.captures == 1  # a page read must not walk the app again
    assert page2["page"] == 2 and page2["element_offset"] == 100
    assert [e["index"] for e in page2["elements"]] == list(range(101, 201))
    assert page2["total_elements"] == 200
    assert page2["elements_generation"] == first["elements_generation"]
    assert "capture elements page 2 (elements 100-199 of 200" in page2["summary"]
    assert "last page" in page2["summary"]
    assert "pagination cannot recover them" in page2["summary"]  # the walk ceiling travels with pages
    past = _call({"action": "capture", "page": 3}, backend=b)
    assert past["code"] == "element_offset_out_of_range"


def test_element_offset_slices_and_wins_over_page():
    b = _FakeBackend(_capture(250))
    first = _call({"action": "capture", "mode": "ax"}, backend=b)
    assert "ax_capped" not in first  # ax_max_elements=0: the driver walk was not capped
    assert "accessibility walk capped" not in first["summary"]
    off = _call({"action": "capture", "element_offset": 150}, backend=b)
    assert off["element_offset"] == 150 and off["page"] == 2
    assert [e["index"] for e in off["elements"]] == list(range(151, 251))
    assert "ax_capped" not in off
    both = _call({"action": "capture", "page": 1, "element_offset": 150}, backend=b)
    assert both["element_offset"] == 150
    assert "ax_capped" not in both


def test_pages_are_bound_to_the_capture_generation():
    b = _FakeBackend(_capture(200, ax_max_elements=200))
    first = _call({"action": "capture", "mode": "ax"}, backend=b)
    gen1 = first["elements_generation"]
    ok = _call({"action": "capture", "page": 2, "elements_generation": gen1}, backend=b)
    assert ok["page"] == 2 and ok["elements_generation"] == gen1
    stale = _call({"action": "capture", "page": 2, "elements_generation": "old-token"}, backend=b)
    assert stale["code"] == "stale_elements_generation"
    assert stale["elements_generation"] == gen1
    # a newer capture mints a new generation; the old token is refused against it
    b2 = _FakeBackend(_capture(200, ax_max_elements=200))
    second = _call({"action": "capture", "mode": "ax"}, backend=b2)
    assert second["elements_generation"] != gen1
    refused = _call({"action": "capture", "page": 2, "elements_generation": gen1}, backend=b2)
    assert refused["code"] == "stale_elements_generation"
    assert refused["elements_generation"] == second["elements_generation"]


def test_page_without_a_captured_tree_errors():
    out = _call({"action": "capture", "page": 1})
    assert out["code"] == "no_element_spill"


def test_pagination_is_session_scoped():
    b = _FakeBackend(_capture(200, ax_max_elements=200))
    _call({"action": "capture", "mode": "ax"}, session_id="sess-A", backend=b)
    assert _call({"action": "capture", "page": 1}, session_id="sess-A", backend=b)["page"] == 1
    other = _call({"action": "capture", "page": 1}, session_id="sess-B", backend=b)
    assert other["code"] == "no_element_spill"


def test_bad_pagination_args():
    b = _FakeBackend(_capture(200, ax_max_elements=200))
    _call({"action": "capture", "mode": "ax"}, backend=b)
    assert _call({"action": "capture", "page": 0}, backend=b)["code"] == "bad_pagination_args"
    assert _call({"action": "capture", "element_offset": -1}, backend=b)["code"] == "bad_pagination_args"


def test_schema_exposes_pagination_properties():
    from tools.computer_use.schema import COMPUTER_USE_SCHEMA
    props = COMPUTER_USE_SCHEMA["parameters"]["properties"]
    assert props["page"]["type"] == "integer"
    assert props["element_offset"]["type"] == "integer"
    assert props["elements_generation"]["type"] == "string"
    assert "ax_max_elements" in props["page"]["description"]


def test_a_newer_capture_without_a_spill_tombstones_the_old_tree():
    b = _FakeBackend([_capture(200, ax_max_elements=200), _capture(10)])
    first = _call({"action": "capture", "mode": "ax"}, backend=b)
    gen1 = first["elements_generation"]
    second = _call({"action": "capture", "mode": "ax"}, backend=b)
    assert "elements_generation" not in second  # no spill -> no token advertised
    assert "page the rest" not in second["summary"]
    stale = _call({"action": "capture", "page": 1, "elements_generation": gen1}, backend=b)
    assert stale["code"] == "stale_elements_generation"
    assert _call({"action": "capture", "page": 1}, backend=b)["code"] == "no_element_spill"


def test_capture_without_session_advertises_no_token_or_paging():
    b = _FakeBackend(_capture(200, ax_max_elements=200))
    with patch.object(cu_tool, "_new_backend", return_value=b):
        out = json.loads(cu_tool.handle_computer_use({"action": "capture", "mode": "ax"}))
    assert "elements_generation" not in out
    assert "page the rest" not in out["summary"]
    assert "truncated to 100 of 200 elements (presentation cap); pass app= to narrow scope" in out["summary"]


def test_unaligned_offset_advertises_the_next_offset_only():
    b = _FakeBackend(_capture(350))
    _call({"action": "capture", "mode": "ax"}, backend=b)
    off = _call({"action": "capture", "element_offset": 150}, backend=b)
    assert off["element_offset"] == 150 and off["page"] == 2
    assert "request element_offset=250 for the next page" in off["summary"]
    assert "request page" not in off["summary"]


def test_pagination_rejects_non_integer_args():
    b = _FakeBackend(_capture(200, ax_max_elements=200))
    _call({"action": "capture", "mode": "ax"}, backend=b)
    assert _call({"action": "capture", "page": True}, backend=b)["code"] == "bad_pagination_args"
    assert _call({"action": "capture", "element_offset": 1.5}, backend=b)["code"] == "bad_pagination_args"


def test_lru_evicts_the_oldest_session_tree():
    b = _FakeBackend(_capture(200, ax_max_elements=200))
    for i in range(cu_tool._ELEMENT_TREE_CACHE_MAX + 1):
        _call({"action": "capture", "mode": "ax"}, session_id=f"sess-{i}", backend=b)
    assert len(cu_tool._ELEMENT_TREE_CACHE) == cu_tool._ELEMENT_TREE_CACHE_MAX
    assert _call({"action": "capture", "page": 1}, session_id="sess-0", backend=b)["code"] == "no_element_spill"
    newest = f"sess-{cu_tool._ELEMENT_TREE_CACHE_MAX}"
    assert _call({"action": "capture", "page": 1}, session_id=newest, backend=b)["page"] == 1


def test_a_detached_sessions_capture_does_not_repopulate_the_retired_tree():
    b = _FakeBackend(_capture(200, ax_max_elements=200))
    first = _call({"action": "capture", "mode": "ax"}, backend=b)
    gen1 = first["elements_generation"]
    key = cu_tool._scoped_sid("sess-1")
    with cu_tool._backend_lock:
        cu_tool._detach_locked(key)
    # an in-flight capture from the retired backend finishes after detach: it must not cache its tree
    late = json.loads(cu_tool._capture_response(_capture(200, ax_max_elements=200), session_id="sess-1", backend=b))
    assert "elements_generation" not in late
    assert "page the rest" not in late["summary"]
    assert _call({"action": "capture", "page": 1, "elements_generation": gen1}, backend=b)["code"] == "no_element_spill"
