"""Tagged raw adoption and typed ownership regressions."""

import json
from dataclasses import replace
from itertools import permutations

import pytest
from test_pool_open import execute
from test_review_repairs import put, view

from hermes_upgrade.passes.machine import Machine

CODEX = "openai-codex"


def grant(row_id, access, refresh, score, *, source="device_code"):
    return {
        "id": row_id,
        "source": source,
        "auth_type": "oauth",
        "priority": 0,
        "access_token": access,
        "refresh_token": refresh,
        "last_refresh": score,
    }


@pytest.mark.parametrize("suppress", [True, False])
def test_shared_device_row_without_local_block(tmp_path, suppress):
    # v2026.9.21:hermes_cli/auth_oauth_grants.py:272-307,441-466 matches by shared
    # access and keeps the root identity. agent/credential_pool.py:831-842,857-935,
    # 2719-2744 seeds into the remaining local owner's list from the effective block.
    root = tmp_path / "auth.json"
    profile = tmp_path / "profiles/named/auth.json"
    old = grant("root", "PLACEHOLDER-A", "PLACEHOLDER-B", 10)
    newer = grant("copy", "PLACEHOLDER-A", "PLACEHOLDER-C", 20)
    block = {
        "tokens": {key: old[key] for key in ("access_token", "refresh_token")},
        "last_refresh": 10,
    }
    put(root, {
        "providers": {CODEX: block},
        "credential_pool": {CODEX: [old]},
        "suppressed_sources": {CODEX: ["device_code"] if suppress else []},
    })
    put(profile, {
        "providers": {},
        "credential_pool": {CODEX: [newer, {"id": "peer", "source": "manual", "priority": 1}]},
    })
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    (owner,) = view(root)["credential_pool"][CODEX]
    peer, seeded = view(profile)["credential_pool"][CODEX]
    assert owner["id"] == "root"
    assert owner["last_refresh"] == 20  # Root started before this profile's raw heal.
    assert peer["id"] == "peer"
    assert seeded["id"] not in {"copy", "root", "peer"}
    assert seeded["source"] == "device_code" and seeded["last_refresh"] == 10
    execute(tmp_path, "0.21.3", "0.21.4")
    assert view(root)["credential_pool"][CODEX][0]["last_refresh"] == (20 if suppress else 10)


@pytest.mark.parametrize("peer_type", ["oauth", "api_key"])
def test_round_two_strips_then_reseeds_owned_device_row(tmp_path, peer_type):
    # v2026.9.21:G:272-294,441-466 strips the shared seed, but independent
    # rows keep ownership (P:831-842) and P:2393-2405,2719-2744 seeds again.
    root = tmp_path / "auth.json"
    profile = tmp_path / "profiles/named/auth.json"
    root_row = grant("root", "PLACEHOLDER-A", "PLACEHOLDER-B", 10)
    block = {
        "tokens": {key: root_row[key] for key in ("access_token", "refresh_token")},
        "last_refresh": 10,
    }
    put(root, {"providers": {CODEX: block}, "credential_pool": {CODEX: [root_row]}})
    own = grant("own", "PLACEHOLDER-C", "PLACEHOLDER-D", 20, source="manual")
    if peer_type == "api_key":
        own.pop("refresh_token")
    put(profile, {"providers": {}, "credential_pool": {CODEX: [{**own, "auth_type": peer_type}]}})
    ids = iter(["aaaaaa" * 5 + "aa", "bbbbbb" * 5 + "bb"])
    machine = replace(Machine.current(), new_uuid_hex=lambda: next(ids))
    for expected in ("aaaaaa", "bbbbbb"):
        result, _ = execute(tmp_path, "0.21.3", "0.21.4", machine=machine)
        assert not result.owed
        assert [row["id"] for row in view(profile)["credential_pool"][CODEX]] == ["own", expected]
        assert [row["id"] for row in view(root)["credential_pool"][CODEX]] == ["root"]


def stage_graph(tmp_path, provider, successors):
    paths = [tmp_path / "auth.json"]
    for i in range(len(successors)):
        paths.append(tmp_path / "profiles" / f"p-{i}" / "auth.json")
    pairs = [("PLACEHOLDER-A", "PLACEHOLDER-B", 10), *successors]
    for i, (path, pair) in enumerate(zip(paths, pairs, strict=True)):
        doc = view(path) if path.exists() else {"providers": {}, "credential_pool": {}}
        doc["credential_pool"][provider] = [grant(f"row-{i}", *pair, source="manual")]
        put(path, doc)
    return paths


def test_raw_adoption_survives_duplicate_priority_stop(tmp_path):
    root, profile = stage_graph(tmp_path, "anthropic", (CHAIN[0],))
    doc = view(profile)
    doc["credential_pool"]["anthropic"].extend(
        {"id": "duplicate", "priority": priority, "source": "manual"} for priority in (5, 3)
    )
    put(profile, doc)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    # v2026.9.21:hermes_cli/auth_oauth_grants.py:614-635 commits before
    # agent/credential_pool.py:2997,3043; A30 stops only typed publication.
    assert [item.kind for item in result.owed] == ["damaged"]
    assert view(root)["credential_pool"]["anthropic"][0]["last_refresh"] == 20
    assert [row["id"] for row in view(profile)["credential_pool"]["anthropic"]] == ["duplicate"] * 2


CHAIN = (
    ("PLACEHOLDER-A", "PLACEHOLDER-C", 20),
    ("PLACEHOLDER-D", "PLACEHOLDER-C", 30),
    ("PLACEHOLDER-D", "PLACEHOLDER-E", 40),
)
DIVERGING = (
    ("PLACEHOLDER-C", "PLACEHOLDER-B", 20),
    ("PLACEHOLDER-A", "PLACEHOLDER-D", 30),
)


def test_chain_does_not_revisit_an_earlier_profile(tmp_path):
    root, tail, middle, first = stage_graph(tmp_path, CODEX, CHAIN[::-1])
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    # v2026.9.21:hermes_cli/auth_oauth_grants.py:614-635 visits only the
    # active profile against the current root; an already-open profile stays put.
    assert not result.owed
    assert view(root)["credential_pool"][CODEX][0]["last_refresh"] == 20
    assert CODEX not in view(first)["credential_pool"]
    assert all(CODEX in view(path)["credential_pool"] for path in (tail, middle))


# With the temporary P3 order guard, exercise each actual once-only visit order.
@pytest.mark.parametrize(
    "order,score", tuple(zip(permutations(CHAIN), (40, 30, 20, 20, 30, 20), strict=True))
)
def test_chain_visits_current_root_once(tmp_path, order, score):
    # v2026.9.21:hermes_cli/auth_oauth_grants.py:272-307,441-466,608-635:
    # only a current match advances the root; visits without a match do not retry.
    root, *_ = stage_graph(tmp_path, CODEX, order)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    (owner,) = view(root)["credential_pool"][CODEX]
    assert (owner["id"], owner["last_refresh"]) == ("row-0", score)


@pytest.mark.parametrize("independent", [False, True])
def test_ambiguous_graph_leaves_only_its_component_unsettled(tmp_path, independent):
    paths = stage_graph(tmp_path, CODEX, DIVERGING)
    if independent:
        stage_graph(tmp_path, "xai-oauth", CHAIN[:2])
    before = [path.read_bytes() for path in paths]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    (owed,) = result.owed
    assert CODEX in owed.message and "PLACEHOLDER" not in owed.message
    if independent:
        for path, original in zip(paths, before, strict=True):
            assert view(path)["credential_pool"][CODEX] == json.loads(original)["credential_pool"][CODEX]
        (owner,) = view(paths[0])["credential_pool"]["xai-oauth"]
        assert owner["last_refresh"] == 30
    else:
        assert [path.read_bytes() for path in paths] == before
