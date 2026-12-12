"""Tagged raw adoption and typed ownership regressions."""

import json
from itertools import permutations

import pytest
from test_pool_open import execute
from test_review_repairs import put, view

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
    assert owner["last_refresh"] == (20 if suppress else 10)
    assert peer["id"] == "peer"
    assert seeded["id"] not in {"copy", "root", "peer"}
    assert seeded["source"] == "device_code" and seeded["last_refresh"] == 10
    assert execute(tmp_path, "0.21.3", "0.21.4")[1] == [True]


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


CHAIN = (
    ("PLACEHOLDER-A", "PLACEHOLDER-C", 20),
    ("PLACEHOLDER-D", "PLACEHOLDER-C", 30),
    ("PLACEHOLDER-D", "PLACEHOLDER-E", 40),
)
DIVERGING = (
    ("PLACEHOLDER-C", "PLACEHOLDER-B", 20),
    ("PLACEHOLDER-A", "PLACEHOLDER-D", 30),
)


@pytest.mark.parametrize("order", list(permutations(CHAIN)))
def test_chain_settles_against_current_root(tmp_path, order):
    # v2026.9.21:hermes_cli/auth_oauth_grants.py:272-307,441-466,608-635:
    # each call consumes a matching fork and carries only fresher material into the owner.
    root, *profiles = stage_graph(tmp_path, CODEX, order)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    (owner,) = view(root)["credential_pool"][CODEX]
    assert (owner["id"], owner["last_refresh"]) == ("row-0", 40)
    assert all(CODEX not in view(path)["credential_pool"] for path in profiles)
    assert execute(tmp_path, "0.21.3", "0.21.4")[1] == [True]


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
