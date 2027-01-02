"""The pulled catalog: packaged JSON is the offline truth, a GitHub fetch
swaps entries in memory only, and min_engine gates day-0 models.

Nothing here touches disk beyond the packaged file — the design constraint
is that a git checkout must never see a dirty tracked catalog.json."""

from __future__ import annotations

import dataclasses
import io
import json
import urllib.request

from types import SimpleNamespace

import pytest

import hermes_cli.local_runtime.catalog as cat

# The never-refreshed state a freshly started backend has (nothing calls refresh at import).
_NEVER_REFRESHED = cat._last_refresh_attempt


@pytest.fixture(autouse=True)
def _reset_refresh_state(monkeypatch):
    """Each test starts never-refreshed with the packaged catalog."""
    monkeypatch.setattr(cat, "_last_refresh_attempt", _NEVER_REFRESHED)
    monkeypatch.setattr(cat, "_last_fetched_ids", None)
    packaged = cat._packaged_catalog()
    monkeypatch.setattr(cat, "CATALOG", packaged)
    yield


def _doc_from(entries):
    """A fetchable catalog document built by mutating the packaged JSON."""
    from importlib.resources import files

    doc = json.loads(files("hermes_cli.local_runtime")
                     .joinpath("catalog.json").read_text(encoding="utf-8"))
    doc["models"] = entries(doc["models"])
    return doc


def _fetch_returns(monkeypatch, doc):
    body = json.dumps(doc).encode()

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: R(body))


def test_packaged_json_round_trips_the_catalog():
    """The packaged JSON must produce a complete, selection-ready catalog:
    every entry carries estimator inputs and at least one variant, and the
    known invariants (best-first ordering, Q4 floor) hold — the same
    contract the literals obeyed."""
    assert len(cat.CATALOG) >= 4
    for e in cat.CATALOG:
        assert e.variants and e.n_ctx_train > 0 and e.per_layer_f16 >= 0
        sizes = [v.size_bytes for v in e.variants]
        assert sizes == sorted(sizes, reverse=True), f"{e.id} not best-first"


def test_refresh_swaps_in_memory_only(monkeypatch, tmp_path):
    """A fetched catalog replaces CATALOG in memory; the packaged file on
    disk is untouched (checkout stays clean)."""
    from importlib.resources import files

    packaged_path = files("hermes_cli.local_runtime").joinpath("catalog.json")
    before = packaged_path.read_text(encoding="utf-8")

    def add_day0(models):
        day0 = dict(models[0])
        day0.update(id="day0-model", display_name="Day 0",
                    description="new", min_engine="b99999")
        return models + [day0]

    _fetch_returns(monkeypatch, _doc_from(add_day0))
    assert cat.refresh_catalog(force=True) is True
    assert "day0-model" in {e.id for e in cat.CATALOG}
    assert cat.catalog_by_id()["day0-model"].min_engine == "b99999"
    assert packaged_path.read_text(encoding="utf-8") == before


def test_refresh_failure_keeps_current_catalog(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    ids_before = [e.id for e in cat.CATALOG]
    assert cat.refresh_catalog(force=True) is False
    assert [e.id for e in cat.CATALOG] == ids_before


def test_refresh_rejects_wrong_schema(monkeypatch):
    doc = _doc_from(lambda m: m)
    doc["schema_version"] = cat._SCHEMA_VERSION + 1
    _fetch_returns(monkeypatch, doc)
    ids_before = [e.id for e in cat.CATALOG]
    assert cat.refresh_catalog(force=True) is False
    assert [e.id for e in cat.CATALOG] == ids_before


def test_loader_ignores_unknown_fields():
    doc = _doc_from(lambda m: m)
    doc["models"][0]["future_field"] = {"anything": True}
    entries = cat._load_catalog(doc)
    assert entries[0].id == doc["models"][0]["id"]


def test_min_engine_gate(monkeypatch):
    from hermes_cli.web_routers.local_models import _engine_too_old

    from hermes_cli.local_runtime.binaries import Engine
    from pathlib import Path

    monkeypatch.setattr("hermes_cli.local_runtime.binaries.installed_engine",
                        lambda *args, **kwargs: Engine("cpu", "b10362", Path("unused")))
    assert _engine_too_old("") is False, "no requirement, no gate"
    assert _engine_too_old("b10000") is False, "installed engine suffices"
    assert _engine_too_old("b10363") is True, "newer requirement gates"


def test_first_refresh_is_due_shortly_after_boot(monkeypatch):
    """time.monotonic() counts from boot: a backend started a minute after boot must still fetch
    on first use instead of treating "never refreshed" as refreshed at boot."""
    monkeypatch.setattr(cat, "time", SimpleNamespace(monotonic=lambda: 60.0))
    started = []

    class _Thread:
        def __init__(self, target, **_kw):
            self._target = target

        def start(self):
            started.append(self._target)

    monkeypatch.setattr(cat, "threading", SimpleNamespace(Thread=_Thread))
    cat.refresh_catalog_soon()
    assert started == [cat.refresh_catalog]

    _fetch_returns(monkeypatch, _doc_from(lambda m: m))
    assert cat.refresh_catalog() is True
    # The attempt is now stamped, so the TTL gate holds for the next six hours.
    assert cat.refresh_catalog() is False


def test_refresh_keeps_local_only_entries(monkeypatch):
    """An entry present in the packaged catalog but absent from the fetch (community or
    locally added models) survives the in-memory swap at the tail position; shared ids
    keep taking the repo version. Without this a startup refresh clobbers packaged
    additions and preset generation loses their mmproj/sampling/window keys."""
    def drop_last(models):
        return models[:-1]

    _fetch_returns(monkeypatch, _doc_from(drop_last))
    before = [e.id for e in cat.CATALOG]
    dropped = before[-1]
    assert cat.refresh_catalog(force=True) is True
    after = [e.id for e in cat.CATALOG]
    assert dropped in after, "local-only entry must survive the refresh"
    assert after[-1] == dropped, "kept local entries land at the tail"
    assert len(after) == len(before)
    assert set(after) == set(before)


def test_refresh_rollback_withdraws_a_previously_fetched_remote_only_model(monkeypatch):
    """A model introduced by an earlier remote refresh is remote state, not a local
    addition: when a later refresh withdraws it, it must disappear (the module's
    rollback contract — a reverted commit on main heals every install on its next
    fetch). Only entries never seen in any successful fetch are kept across the swap."""
    import copy

    from importlib.resources import files

    packaged_doc = json.loads(files("hermes_cli.local_runtime")
                             .joinpath("catalog.json").read_text(encoding="utf-8"))
    template = copy.deepcopy(packaged_doc["models"][0])
    template["id"] = "remote-only-model"
    template["display_name"] = "Remote Only Model"

    # Refresh A: the repo introduces a model the packaged catalog does not have.
    _fetch_returns(monkeypatch, _doc_from(lambda models: [*models, copy.deepcopy(template)]))
    assert cat.refresh_catalog(force=True) is True
    assert "remote-only-model" in [e.id for e in cat.CATALOG]

    # Refresh B: the repo withdraws it (fetch now equals the packaged document).
    _fetch_returns(monkeypatch, _doc_from(lambda models: models))
    assert cat.refresh_catalog(force=True) is True
    assert "remote-only-model" not in [e.id for e in cat.CATALOG], \
        "a withdrawn remote entry must roll back, not be retained as local"
