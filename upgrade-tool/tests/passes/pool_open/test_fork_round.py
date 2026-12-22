"""Tagged raw adoption and typed ownership regressions."""

import base64
import json
from dataclasses import replace
from itertools import permutations
from time import perf_counter
from tracemalloc import get_traced_memory, start, stop

import pytest
from test_pool_open import execute
from test_review_repairs import put, view

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.txn import Context
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.pool_open import BINDING, VARIANTS, _fork_holds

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


@pytest.mark.parametrize("pair", [("0.21.1", "0.21.2"), ("0.21.3", "0.21.4"), ("0.21.4", "0.21.5")])
@pytest.mark.parametrize("root_suppressed", [True, False])
def test_row_lineage_joins_blocks_without_shared_block_material(tmp_path, pair, root_suppressed):
    # PC-5 (review 3 F4): v2026.9.11 G:439-447 (= v2026.9.21 G:441-449) sets
    # lineage_proven for ANY pool-row match and strips the row; G:345-382 then
    # joins the blocks on that lineage although they share no token: the profile
    # block is dropped and adopted only if fresher. The profile still owns its
    # peer, so its typed open seeds device_code from the now-effective root block
    # (v2026.9.21 P:831-842,2719-2744) with a generated id.
    root = tmp_path / "auth.json"
    profile = tmp_path / "profiles/named/auth.json"
    shared = grant("r", "PLACEHOLDER-AP", "PLACEHOLDER-BP", 20, source="manual")
    put(root, {
        "providers": {CODEX: {"tokens": {"access_token": "PLACEHOLDER-AR", "refresh_token": "PLACEHOLDER-BR"},
                              "last_refresh": 30}},
        "credential_pool": {CODEX: [shared]},
        "suppressed_sources": {CODEX: ["device_code"] if root_suppressed else []},
    })
    seed = {**grant("p1", "PLACEHOLDER-AP", "PLACEHOLDER-BP", 20), "priority": 1}
    peer = {"id": "k", "source": "manual", "auth_type": "api_key", "priority": 0,
            "access_token": "PLACEHOLDER-K"}
    put(profile, {
        "providers": {CODEX: {"tokens": {"access_token": "PLACEHOLDER-AP", "refresh_token": "PLACEHOLDER-BP"},
                              "last_refresh": 20}},
        "credential_pool": {CODEX: [peer, seed]},
    })
    ids = iter(["c" * 32, "d" * 32])
    result, _ = execute(tmp_path, *pair, machine=replace(Machine.current(), new_uuid_hex=lambda: next(ids)))
    assert not result.owed
    local = view(profile)
    assert CODEX not in local["providers"]
    kept, reseeded = local["credential_pool"][CODEX]
    assert kept["id"] == "k"
    assert reseeded["id"] not in ("p1", "r", "k") and reseeded["source"] == "device_code"
    assert (reseeded["access_token"], reseeded["refresh_token"]) == ("PLACEHOLDER-AR", "PLACEHOLDER-BR")
    owner = view(root)
    assert owner["providers"][CODEX]["last_refresh"] == 30  # equal/older block is not adopted
    assert owner["credential_pool"][CODEX][0]["id"] == "r"


def jwt(subject: str) -> str:
    body = base64.urlsafe_b64encode(json.dumps({"sub": subject}).encode()).decode().rstrip("=")
    return f"PLACEHOLDER.{body}.PLACEHOLDER"


@pytest.mark.parametrize("same_id", [False, True])
def test_same_account_fold_at_0211_is_reported_by_provider(tmp_path, same_id):
    # A32: v2026.9.7 G:186-221 matches by account identity when ID and material
    # differ; G:441-466 strips the profile row and adopts the fresher material.
    # The committed fold names the provider only; a plain copy (same ID) is no fold.
    root = tmp_path / "auth.json"
    profile = tmp_path / "profiles/named/auth.json"
    owner = {**grant("r", jwt("PLACEHOLDER-S1"), "PLACEHOLDER-B", 10, source="manual")}
    other = {**grant("r" if same_id else "p", jwt("PLACEHOLDER-S1") + "X", "PLACEHOLDER-D", 20,
                     source="manual")}
    put(root, {"providers": {}, "credential_pool": {CODEX: [owner]}})
    put(profile, {"providers": {}, "credential_pool": {CODEX: [other]}})
    result, _ = execute(tmp_path, "0.21.0", "0.21.1")
    folds = [item.message for item in result.owed if "one account" in item.message]
    expected = f"auth.json#{CODEX}: Two sign-ins of one account were joined into the main profile's sign-in, "
    assert folds == ([] if same_id else [expected + "as Hermes 0.21.1 does."])
    assert CODEX not in view(profile)["credential_pool"]
    assert view(root)["credential_pool"][CODEX][0]["refresh_token"] == "PLACEHOLDER-D"
    execute(tmp_path, "0.21.0", "0.21.1")  # nothing left to fold
    again, _ = execute(tmp_path, "0.21.0", "0.21.1")
    assert not [item for item in again.owed if "one account" in item.message]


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


def test_disjoint_grant_proceeds_with_ambiguous_grant_in_same_provider(tmp_path):
    # F6: v2026.9.21:hermes_cli/auth_oauth_grants.py:272-294,441-466.
    root, first, second, independent = stage_graph(tmp_path, CODEX, DIVERGING + CHAIN[:1])
    for index, path in enumerate((root, first, second, independent)):
        doc = view(path)
        rows = doc["credential_pool"][CODEX]
        if index in (0, 3):
            # Manual rows: a device_code row without a block is pruned by the
            # typed opener (P:3027-3035), which couples it to the other visits.
            rows[:] = ([] if index else rows) + [
                grant("independent", "PLACEHOLDER-G", f"PLACEHOLDER-H-{index}", 10 + index,
                      source="manual"),
            ]
        if index in (1, 2):
            rows[0]["id"] = "row-0"
            rows[0]["last_refresh"] = 20
        doc["credential_pool"][CODEX] = rows
        put(path, doc)
    before = [path.read_bytes() for path in (first, second)]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    (owed,) = result.owed
    assert CODEX in owed.message and "PLACEHOLDER" not in owed.message
    assert [path.read_bytes() for path in (first, second)] == before
    assert CODEX not in view(independent)["credential_pool"]
    assert {row["id"]: row["last_refresh"] for row in view(root)["credential_pool"][CODEX]} == {
        "row-0": 10, "independent": 13,
    }


@pytest.mark.parametrize("count", [1, 5, 20, 60, 200])
def test_ordinary_clone_round_has_linear_cost(tmp_path, count, monkeypatch):
    # P4-07: the bound asserted here is the ORDER ANALYSIS (PC-2's analyzer): time and traced
    # memory for 1..200 profiles. The whole release pair (detection, staging, publication) runs
    # at every count below for its outcome only: its time is dominated by the engine's staged
    # lookups and fsyncs, outside this pass, and is measured and reported, not gated (P4-07 is
    # closed under owner ruling A).
    # F2: the ordinary cloned grant matches by copied ID and cannot replace
    # an equally fresh root (v2026.9.21:hermes_cli/auth_oauth_grants.py:272-307,441-466).
    root, *profiles = stage_graph(tmp_path, CODEX, (("PLACEHOLDER-A", "PLACEHOLDER-B", 10),) * count)
    for path in profiles:
        doc = view(path)
        doc["credential_pool"][CODEX][0]["id"] = "row-0"
        put(path, doc)
    before = root.stat()
    installation = discover(tmp_path)
    views = tuple(View(home, tmp_path, readonly=True) for home in installation.homes)
    ctx = Context(views[0], views, "0.21.3", "0.21.4", detect(installation), lambda *_: None, None)
    slots = plan.PLANS["0.21.4"]["pool-open"]
    variants = [v for v in VARIANTS if any((v.routine, v.since) == (s.routine, s.since) for s in slots)]
    registry = Registry({"0.21.4": {"pool-open": slots}}, plan.PASSES, {"pool-open": BINDING}, variants)
    actions = [registry.resolve("0.21.4", slot) for slot in slots]
    machine = Machine.current()
    start()
    try:
        clock = perf_counter()
        assert not _fork_holds(ctx, machine, actions)
        elapsed = perf_counter() - clock
        _, peak = get_traced_memory()
    finally:
        stop()
    assert elapsed < min(2, 0.25 + 0.008 * count)
    assert peak < 16_384 + count * 5_000
    monkeypatch.setattr("os.fsync", lambda fd: None)  # durability is the engine tests' concern
    clock = perf_counter()
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    print(f"clone profiles={count} order analysis={elapsed:.3f}s peak traced bytes={peak} "
          f"whole pair (fsync stubbed)={perf_counter() - clock:.3f}s")
    assert not result.owed
    assert all(CODEX not in view(path)["credential_pool"] for path in profiles)
    assert (root.stat().st_ino, root.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_root_typed_seed_can_change_order_outcome(tmp_path):
    root, *profiles = stage_graph(tmp_path, CODEX, (("PLACEHOLDER-A", "PLACEHOLDER-B", 10),) * 2)
    doc = view(root)
    doc["credential_pool"][CODEX][0]["source"] = "device_code"
    doc["providers"][CODEX] = {
        "tokens": {"access_token": "PLACEHOLDER-C", "refresh_token": "PLACEHOLDER-D"},
        "last_refresh": 20,
    }
    put(root, doc)
    # v2026.9.21:agent/credential_pool.py:2719-2744,2985-3057: seeding
    # root's device row before the profile heal destroys the shared-material match.
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    (owed,) = result.owed
    assert CODEX in owed.message
    assert all(CODEX in view(path)["credential_pool"] for path in profiles)
    assert view(root)["credential_pool"][CODEX][0]["last_refresh"] == 20


CHAIN = (
    ("PLACEHOLDER-A", "PLACEHOLDER-C", 20),
    ("PLACEHOLDER-D", "PLACEHOLDER-C", 30),
    ("PLACEHOLDER-D", "PLACEHOLDER-E", 40),
)
DIVERGING = (
    ("PLACEHOLDER-C", "PLACEHOLDER-B", 20),
    ("PLACEHOLDER-A", "PLACEHOLDER-D", 30),
)


# Different tagged once-only orders yield scores 20, 30 and 40, so the
# offline pass must not pick a visit order (PC-2).
@pytest.mark.parametrize("order", list(permutations(CHAIN)))
def test_chain_with_no_stored_visit_order_is_withheld(tmp_path, order):
    paths = stage_graph(tmp_path, CODEX, order)
    before = [path.read_bytes() for path in paths]
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    (owed,) = result.owed
    assert CODEX in owed.message
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("independent", [False, True])
def test_ambiguous_graph_leaves_only_its_component_unsettled(tmp_path, independent):
    paths = stage_graph(tmp_path, CODEX, DIVERGING)
    if independent:
        stage_graph(tmp_path, "xai-oauth", (CHAIN[0], ("PLACEHOLDER-A", "PLACEHOLDER-C", 30)))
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
