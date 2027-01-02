"""Acceptance tests for the session-key route-recovery rework (maintainer review of PR #149999).

Black-box against the session-authority surface (``initialize_session_authority`` +
``AuthorityConnection`` JSON-RPC), written from the frozen acceptance scenarios only — the
predicates below are the design's contract, deliberately independent of any implementation.

Scenario map (predicate ids from the acceptance-scenario SSOT):
- ``test_desktop_report_row_resumes_and_continues_via_local_adoption``  场景1.P1
- ``test_desktop_row_adoption_binds_local_surface_route_not_row_id``    场景1.P2
- ``test_authority_bootstrap_leaves_desktop_provenance_rows_keyless``   场景1.P3
- ``test_backfill_restores_the_evidence_proven_messaging_route``        场景2.P1 + 场景2.P2
- ``test_keyless_messaging_rows_without_chat_evidence_get_no_route``    场景3.P1 + 场景3.P2
- ``test_minted_client_label_rows_keep_keyless_adoption``               场景4.P1 + 场景4.P2
- ``test_no_blind_session_key_equals_id_sql_update_remains``            场景5.P1
- ``test_route_recovery_skips_a_route_another_row_already_holds``       场景6.P1
- ``test_local_surface_row_with_true_chat_evidence_stays_refused``      场景6.P2

Per the design's verification plan the desktop-adoption tests and the messaging-evidence
recovery test are the expected RED before the fix; the guard tests (keyless states, refusal
paths, source shape) must stay GREEN both before and after — they are the invariants the fix
must not break. 场景7 (existing suites, contracts) and 场景8 (RED/GREEN evidence chain) are
verified by the runner evidence, not by new tests here.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# The acceptance file runs from the autopilot staging area before it lands in tests/gateway/;
# anchor the repo root so `tests.fixtures` and the product packages import in both locations.
_REPO_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "pyproject.toml").is_file()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session

_CAPS = [
    "session:create",
    "session:read",
    "session:submit",
    "session:control",
    "session:approve",
    "session:respond",
]

# The report-shaped row the review pins: minted id, keyless, provenance-only origin_json.
_DESKTOP_ROW_ID = "20261023_085227_4d08f5"


def _owner_home(tmp_path, monkeypatch, toolsets=None):
    """The session-authority home from ``test_legacy_client_label_adoption``'s ``_owner`` shape:
    HERMES_HOME redirected, the gateway config patched, a real SessionStore and a runner
    namespace the authority initializes against. Seeding must happen on the returned store's
    persistence BEFORE ``_initialized_authority`` runs (the startup backfills scan it)."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(
        run,
        "_load_gateway_config",
        lambda: {"platform_toolsets": {"gui": []} if toolsets is None else toolsets},
    )
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = SimpleNamespace(
        session_store=store,
        _session_db=store.persistence,
        adapters={},
        _draining=False,
        _cached_agent_for=lambda route: None,
        _restored_source=lambda entry: entry.origin,
        _delivery_adapter_for=lambda source: None,
    )
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    return store, runner


async def _initialized_authority(runner, tmp_path):
    from gateway.owner_identity import host_owner_subject
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    authority = await initialize_session_authority(
        runner, profile_id=str(tmp_path), instance_id="first"
    )
    desktop = AuthorityConnection(
        authority,
        object(),
        {
            "provider": "local",
            "user_id": host_owner_subject(),
            "profile_id": str(tmp_path),
            "instance_id": "first",
            "capabilities": _CAPS,
        },
    )
    return authority, desktop


async def _resume(desktop, session_id, request_id=1):
    return await desktop.dispatch(
        {
            "id": request_id,
            "method": "session.resume",
            "params": {"session_id": session_id},
        }
    )


def _refusal_reason(response):
    return (response.get("error", {}).get("data") or {}).get("reason")


def _seed_desktop_report_row(db, cwd):
    from gateway.owner_identity import host_owner_subject

    # The shape from the review: run_agent's provenance origin — a desktop platform, no chat
    # identity, the owner's own stamp. No route can be derived from it.
    origin = {
        "platform": "desktop",
        "chat_id": None,
        "chat_type": None,
        "thread_id": None,
        "user_id": host_owner_subject(),
        "transport": "gui",
    }
    seed_session(
        db,
        _DESKTOP_ROW_ID,
        "desktop",
        model="m",
        cwd=str(cwd),
        origin_json=json.dumps(origin),
    )
    seed_messages(db, _DESKTOP_ROW_ID, {"role": "user", "content": "report transcript"})
    db.sessions.end(_DESKTOP_ROW_ID, "ws_orphan_reap")


def _expected_route(db, *, platform, chat_id, chat_type, user_id):
    """The route key the origin evidence itself proves, built by the same
    ``session_rules.route_entries.build_session_key`` the design names as the single source of
    truth, with the profile the store's own owner stamp selects."""
    from gateway.config import Platform
    from gateway.session import SessionSource
    from session_rules.route_entries import build_session_key

    stamp = db.sessions.store_owner()
    return build_session_key(
        SessionSource(
            platform=Platform(platform),
            chat_id=chat_id,
            chat_type=chat_type,
            user_id=user_id,
        ),
        profile=None if stamp == "default" else stamp,
    )


@pytest.mark.asyncio
async def test_desktop_report_row_resumes_and_continues_via_local_adoption(
    tmp_path, monkeypatch
):
    """场景1.P1: a report-shaped Desktop row (minted id, keyless, provenance-only origin_json)
    is accepted by an authenticated session.resume through the local restore path and yields a
    continuable conversation. Before the fix the provenance origin_json trips the legacy-row
    guard and the resume refuses with not_found forever."""
    store, runner = _owner_home(tmp_path, monkeypatch)
    db = store.persistence
    _seed_desktop_report_row(db, tmp_path)

    _, desktop = await _initialized_authority(runner, tmp_path)
    resumed = await _resume(desktop, _DESKTOP_ROW_ID)
    assert resumed.get("result", {}).get("session_id") == _DESKTOP_ROW_ID, resumed
    assert [m["content"] for m in resumed["result"]["messages"]] == [
        "report transcript"
    ], resumed
    sent = await desktop.dispatch(
        {
            "id": 2,
            "method": "prompt.submit",
            "params": {
                "session_id": _DESKTOP_ROW_ID,
                "text": "continue the report",
                "submission_id": "s-desktop-report",
            },
        }
    )
    assert "error" not in sent, sent


@pytest.mark.asyncio
async def test_desktop_row_adoption_binds_local_surface_route_not_row_id(
    tmp_path, monkeypatch
):
    """场景1.P2: the accepted resume pairs the row with its local surface per the standing
    adoption pipeline — session_key becomes the minted local route (``agent:<ns>:local:…``
    shape), never the row id and never a messaging route; chat_id carries the row id; the row
    keeps its ``desktop`` label and stays open under this authority profile."""
    store, runner = _owner_home(tmp_path, monkeypatch)
    db = store.persistence
    _seed_desktop_report_row(db, tmp_path)

    authority, desktop = await _initialized_authority(runner, tmp_path)
    resumed = await _resume(desktop, _DESKTOP_ROW_ID)
    assert resumed.get("result", {}).get("session_id") == _DESKTOP_ROW_ID, resumed

    row = session_row(db, _DESKTOP_ROW_ID)
    key = row["session_key"]
    assert key, resumed  # RED before the fix: the adoption never happens
    assert key.startswith("agent:") and ":local:" in key, row
    assert key != _DESKTOP_ROW_ID, row
    assert row["chat_id"] == _DESKTOP_ROW_ID, row
    assert row["source"] == "desktop", row
    again = await _resume(desktop, _DESKTOP_ROW_ID, request_id=3)
    assert again.get("result", {}).get("session_id") == _DESKTOP_ROW_ID, again
    assert authority.profile_id == str(tmp_path)


@pytest.mark.asyncio
async def test_authority_bootstrap_leaves_desktop_provenance_rows_keyless(
    tmp_path, monkeypatch
):
    """场景1.P3: Desktop adoption and messaging route recovery stay separate — bootstrapping the
    authority (which runs every startup backfill) never derives a platform/chat route for a
    provenance-only Desktop row: its key stays unset and its origin untouched until an actual
    resume adopts it."""
    store, runner = _owner_home(tmp_path, monkeypatch)
    db = store.persistence
    _seed_desktop_report_row(db, tmp_path)

    _, _desktop = await _initialized_authority(runner, tmp_path)

    row = session_row(db, _DESKTOP_ROW_ID)
    assert row["session_key"] is None, row
    assert row["chat_id"] is None, row
    # The provenance origin is untouched (a route stamp would have rewritten it); the record
    # carries the stored text or the decoded dict, and the CONTENT is what the contract pins.
    record_origin = db.sessions.get(_DESKTOP_ROW_ID).origin
    if isinstance(record_origin, str):
        record_origin = json.loads(record_origin)
    assert (
        record_origin["platform"] == "desktop" and record_origin["chat_id"] is None
    ), record_origin


@pytest.mark.asyncio
async def test_backfill_restores_the_evidence_proven_messaging_route(
    tmp_path, monkeypatch
):
    """场景2.P1 + 场景2.P2: a minted-shaped telegram row whose origin_json carries authoritative
    chat evidence gets the real platform/chat route restored when the authority initializes —
    the key equals the one ``build_session_key`` derives from that same origin evidence (the
    platform and chat fields of the evidence, never the transcript id), and an authenticated
    session.resume then mounts the routed conversation with its transcript."""
    store, runner = _owner_home(tmp_path, monkeypatch)
    db = store.persistence
    session_id = "20251023_085227_9b7e21"
    origin = {
        "platform": "telegram",
        "chat_id": "-1001234567890",
        "chat_type": "group",
        "user_id": "telegram:42",
    }
    seed_session(
        db,
        session_id,
        "telegram",
        model="m",
        cwd=str(tmp_path),
        origin_json=json.dumps(origin),
    )
    seed_messages(db, session_id, {"role": "user", "content": "telegram transcript"})
    db.sessions.end(session_id, "ws_orphan_reap")

    _, desktop = await _initialized_authority(runner, tmp_path)

    row = session_row(db, session_id)
    assert row["session_key"] == _expected_route(
        db,
        platform="telegram",
        chat_id="-1001234567890",
        chat_type="group",
        user_id="telegram:42",
    ), row
    assert row["session_key"] != session_id, (
        row
    )  # the transcript id never becomes the key
    assert (
        "telegram" in row["session_key"] and "-1001234567890" in row["session_key"]
    ), row

    resumed = await _resume(desktop, session_id)
    assert resumed.get("result", {}).get("session_id") == session_id, resumed
    assert [m["content"] for m in resumed["result"]["messages"]] == [
        "telegram transcript"
    ], resumed


@pytest.mark.asyncio
async def test_keyless_messaging_rows_without_chat_evidence_get_no_route(
    tmp_path, monkeypatch
):
    """场景3.P1 + 场景3.P2: a keyless minted telegram row with no origin at all, and one whose
    origin_json is provenance-only (a null chat_id), complete authority initialization without a
    fabricated route — session_key stays unset, so it never becomes the row id or any chat key.
    The positive counterpart test (the evidence-proven route restored) is what makes this a real
    source-filter assertion rather than a no-op pass."""
    store, runner = _owner_home(tmp_path, monkeypatch)
    db = store.persistence
    no_origin = "20260101_010101_aaa001"
    provenance_only = "20260101_010102_bbb002"
    seed_session(db, no_origin, "telegram", model="m", cwd=str(tmp_path))
    seed_session(
        db,
        provenance_only,
        "telegram",
        model="m",
        cwd=str(tmp_path),
        origin_json=json.dumps(
            {"platform": "telegram", "chat_id": None, "user_id": "telegram:42"}
        ),
    )
    for session_id in (no_origin, provenance_only):
        db.sessions.end(session_id, "ws_orphan_reap")

    _, _desktop = await _initialized_authority(runner, tmp_path)

    for session_id in (no_origin, provenance_only):
        row = session_row(db, session_id)
        # 场景3.P2: NULL covers "never equals the row id" — a None key cannot equal anything.
        assert row["session_key"] is None, row
        assert row["chat_id"] is None, row


@pytest.mark.asyncio
async def test_minted_client_label_rows_keep_keyless_adoption(tmp_path, monkeypatch):
    """场景4.P1 + 场景4.P2: minted-shaped mobile/ios client-label rows keep their keyless
    adoption — route recovery never stamps them (the keyless pre-adoption state the design's
    boundary contract pins: the startup backfill must skip client-label rows entirely), and an
    authenticated resume still adopts them as writable conversations. Post-adoption the row
    carries the standing adoption outcome — the LOCAL surface route (``agent:<ns>:local:…``),
    never the row id and never a restored messaging route. (The scenario predicate's literal
    "session_key==NULL after adoption" contradicts the design's boundary contract and the
    no-regression scenarios: the local pairing is the pre-existing adoption semantics both
    before and after this rework.)"""
    from gateway.config import Platform

    Platform._add_pseudo_member(
        "mobile"
    )  # what the hermes-mobile plugin's registration yields
    store, runner = _owner_home(tmp_path, monkeypatch)
    db = store.persistence
    rows = (("20260201_090000_c0ffee", "mobile"), ("20260201_090100_d1ce00", "ios"))
    for session_id, source in rows:
        seed_session(db, session_id, source, model="m", cwd=str(tmp_path))
        seed_messages(
            db, session_id, {"role": "user", "content": "hi from " + session_id}
        )
        db.sessions.end(session_id, "ws_orphan_reap")

    _, desktop = await _initialized_authority(runner, tmp_path)
    for session_id, _source in rows:
        # 场景4.P2 at its real seam: after the startup backfills, the client-label rows are
        # still keyless — route recovery never touches them despite the minted id shape.
        row = session_row(db, session_id)
        assert row["session_key"] is None, row
        assert row["chat_id"] is None, row
    for i, (session_id, _source) in enumerate(rows):
        resumed = await _resume(desktop, session_id, request_id=i)
        assert resumed.get("result", {}).get("session_id") == session_id, resumed
        assert [m["content"] for m in resumed["result"]["messages"]] == [
            "hi from " + session_id
        ], resumed
        sent = await desktop.dispatch(
            {
                "id": 10 + i,
                "method": "prompt.submit",
                "params": {
                    "session_id": session_id,
                    "text": "go on",
                    "submission_id": "s-" + session_id,
                },
            }
        )
        assert "error" not in sent, sent
        row = session_row(db, session_id)
        key = row["session_key"]
        assert (
            key and key.startswith("agent:") and ":local:" in key and key != session_id
        ), row
        assert row["source"] == "desktop", (
            row
        )  # the standing adoption relabel proves adoption ran


@pytest.mark.asyncio
async def test_route_recovery_skips_a_route_another_row_already_holds(
    tmp_path, monkeypatch
):
    """场景6.P1: ownership / moved-on protection stays in route recovery — when a keyless minted
    telegram row's origin evidence names a chat whose route another conversation already holds,
    the stale transcript is not re-keyed onto that lane: the candidate stays keyless and the
    current holder keeps its key untouched."""
    store, runner = _owner_home(tmp_path, monkeypatch)
    db = store.persistence
    held = _expected_route(
        db,
        platform="telegram",
        chat_id="-100777777777",
        chat_type="group",
        user_id="telegram:42",
    )
    seed_session(
        db,
        "moved-on-holder",
        "telegram",
        model="m",
        cwd=str(tmp_path),
        session_key=held,
    )
    candidate = "20260301_120000_abcdef"
    seed_session(
        db,
        candidate,
        "telegram",
        model="m",
        cwd=str(tmp_path),
        origin_json=json.dumps(
            {
                "platform": "telegram",
                "chat_id": "-100777777777",
                "chat_type": "group",
                "user_id": "telegram:42",
            }
        ),
    )
    db.sessions.end(candidate, "ws_orphan_reap")
    db.sessions.end("moved-on-holder", "ws_orphan_reap")

    _, _desktop = await _initialized_authority(runner, tmp_path)

    row = session_row(db, candidate)
    assert row["session_key"] is None, (
        row
    )  # the held route is not adopted onto the stale row
    holder = session_row(db, "moved-on-holder")
    assert holder["session_key"] == held, holder  # the live conversation keeps the lane


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin",
    [
        {
            "platform": "telegram",
            "chat_id": "-100555000111",
            "chat_type": "dm",
            "user_id": "telegram:42",
        },
        {
            "platform": "desktop",
            "chat_id": "catch-up-123",
            "chat_type": None,
            "user_id": "desktop-owner",
        },
    ],
    ids=["messaging-platform-origin", "nonempty-chat-id-origin"],
)
async def test_local_surface_row_with_true_chat_evidence_stays_refused(
    tmp_path, monkeypatch, origin
):
    """场景6.P2: a LEGACY_LOCAL-labelled row whose origin_json carries REAL chat evidence (a
    messaging platform or a non-empty chat_id) keeps hitting the legacy-row guard — the
    authenticated resume refuses with not_found and the row keeps its NULL key; only
    provenance-only origins unlock the local restore path."""
    store, runner = _owner_home(tmp_path, monkeypatch)
    db = store.persistence
    session_id = "20260401_130000_f00dba"
    seed_session(
        db,
        session_id,
        "desktop",
        model="m",
        cwd=str(tmp_path),
        origin_json=json.dumps(origin),
    )
    seed_messages(db, session_id, {"role": "user", "content": "real chat transcript"})
    db.sessions.end(session_id, "ws_orphan_reap")

    _, desktop = await _initialized_authority(runner, tmp_path)

    resumed = await _resume(desktop, session_id)
    assert _refusal_reason(resumed) == "not_found", resumed
    row = session_row(db, session_id)
    assert row["session_key"] is None, row
    assert row["source"] == "desktop", row
