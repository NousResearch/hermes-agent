"""PC-9: behaviour contracts for the review-3 code variants the suite did not detect.

Each test names the variant it kills (`variants.py` in the worker scratch re-points them at the
current code). Equivalent variants are argued in the worker report, not tested by a change
detector.
"""

import json
import os
from dataclasses import replace
from datetime import UTC, datetime
from stat import S_IMODE

import pytest
from test_pool_open import execute
from test_review_repairs import put, view

from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.machine import Machine

CODEX = "openai-codex"


def at(seconds: float, **kwargs) -> Machine:
    return replace(Machine.current(), now=lambda: datetime.fromtimestamp(seconds, UTC), **kwargs)


def rotated(tmp_path, observation: dict, now: float) -> dict:
    # A dotenv rotation of an env-sourced row clears its status in memory
    # (v2026.9.21 P:2393-2405); the save merges the disk row back
    # (hermes_cli/auth.py:902-949, `_merge_disk_cooldown_state`).
    auth = tmp_path / "auth.json"
    row = {"id": "seed", "source": "env:OPENROUTER_API_KEY", "secret_fingerprint": "prior", **observation}
    put(auth, {"providers": {}, "credential_pool": {"openrouter": [row]}})
    (tmp_path / ".env").write_bytes(b"OPENROUTER_API_KEY=PLACEHOLDER-A\n")
    result, _ = execute(tmp_path, "0.21.4", "0.21.5", machine=at(now))
    assert not result.owed
    (saved,) = view(auth)["credential_pool"]["openrouter"]
    assert saved["secret_fingerprint"] != "prior"
    return {key: saved.get(key) for key in observation}


def test_b6_equal_recency_keeps_memory_status(tmp_path):
    # `if disk_ts <= mem_ts: return merged` (auth.py:933-935): an undated dead disk
    # status (0) is not newer than the rotated memory row (0).
    assert rotated(tmp_path, {"last_status": "dead", "last_error_code": 401}, 1_000)["last_status"] is None


def test_b8_newer_dead_status_is_restored_without_ttl(tmp_path):
    # Only EXHAUSTED consults `_exhausted_until` (auth.py:936-939); DEAD is restored
    # however old it is.
    observation = {"last_status": "dead", "last_status_at": 10, "last_error_code": 401}
    assert rotated(tmp_path, observation, 1_000_000) == observation


@pytest.mark.parametrize("now,kept", [(10 + 299, True), (10 + 301, False), (10 + 3000, False)])
def test_b7_exhausted_401_uses_the_five_minute_ttl(tmp_path, now, kept):
    # agent/credential_pool.py:133 EXHAUSTED_TTL_401_SECONDS = 5 * 60 and :381-382.
    observation = {"last_status": "exhausted", "last_status_at": 10, "last_error_code": 401}
    result = rotated(tmp_path, observation, now)
    assert result == (observation if kept else dict.fromkeys(observation))


def test_b2_b4_generated_ids_and_falsey_ids(tmp_path):
    # v2026.9.21 P:267 `data.setdefault("id", uuid.uuid4().hex[:6])` fills only a
    # MISSING id; present falsey ids are kept byte for byte (P-2).
    auth = tmp_path / "auth.json"
    put(auth, {"providers": {}, "credential_pool": {"openrouter": [
        {"source": "manual", "priority": 0},
        {"id": "", "source": "manual", "priority": 1},
        {"id": 0, "source": "manual", "priority": 2},
    ]}})
    (tmp_path / ".env").write_bytes(b"OPENROUTER_API_KEY=PLACEHOLDER-A\n")
    issued = iter(["0123456789abcdef" * 2, "fedcba9876543210" * 2])
    machine = replace(Machine.current(), new_uuid_hex=issued.__next__)
    result, _ = execute(tmp_path, "0.21.4", "0.21.5", machine=machine)
    assert not result.owed
    ids = [row["id"] for row in view(auth)["credential_pool"]["openrouter"]]
    assert ids[1:3] == ["", 0]
    # N-1: the stored id-less row takes its ID when the pool loads (P:267), before the
    # dotenv seed allocates one (P:2399).
    assert ids[::3] == ["012345", "fedcba"]


def test_c10_equal_freshness_does_not_adopt_different_material(tmp_path):
    # v2026.9.21 G:130-131,297-307: adoption needs STRICTLY greater freshness; the
    # matched profile copy is stripped either way.
    root, profile = tmp_path / "auth.json", tmp_path / "profiles/p/auth.json"
    row = {"id": "r", "source": "manual", "auth_type": "oauth", "priority": 0, "last_refresh": 10}
    put(root, {"providers": {}, "credential_pool": {CODEX: [{**row, "access_token": "PLACEHOLDER-A",
                                                              "refresh_token": "PLACEHOLDER-B"}]}})
    put(profile, {"providers": {}, "credential_pool": {CODEX: [{**row, "access_token": "PLACEHOLDER-C",
                                                                 "refresh_token": "PLACEHOLDER-D"}]}})
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert view(root)["credential_pool"][CODEX][0]["refresh_token"] == "PLACEHOLDER-B"
    assert CODEX not in view(profile)["credential_pool"]


@pytest.mark.parametrize("field,value", [("source", 3), ("id", {"v": "PLACEHOLDER"})])
def test_a5_unsupported_source_or_id_is_damage(tmp_path, field, value):
    # v2026.9.21 P:2988 `disk_ids = {e.get("id") ...}` raises for an unhashable id;
    # `_is_manual_source` (P:369) calls `.strip()` on a non-string source. The
    # store gets one A03 report and is left byte for byte.
    auth = tmp_path / "auth.json"
    put(auth, {"providers": {}, "credential_pool": {"anthropic": [
        {"id": "a", "source": "manual", "priority": 1},
        {"id": "b", "source": "manual", "priority": 0, field: value},
    ]}})
    before = auth.read_bytes()
    result, _ = execute(tmp_path, "0.21.4", "0.21.5")
    assert [item.kind for item in result.owed] == ["damaged"]
    assert auth.read_bytes() == before


def test_a4_borrowed_malformed_root_rows_stop_the_borrower(tmp_path):
    # A profile without own anthropic rows reads the root's (v2026.9.21 A:870-895);
    # `from_dict` raises on the malformed root row in both loads. Nothing is written.
    root, profile = tmp_path / "auth.json", tmp_path / "profiles/p/auth.json"
    put(root, {"providers": {}, "credential_pool": {"anthropic": [
        {"id": "a", "source": "manual", "auth_type": "oauth", "priority": 0, "access_token": "PLACEHOLDER-A"},
        42,
    ]}})
    put(profile, {"providers": {}, "credential_pool": {}})
    (profile.parent / ".env").write_bytes(b"ANTHROPIC_TOKEN=PLACEHOLDER-T\n")
    before = root.read_bytes(), profile.read_bytes()
    result, _ = execute(tmp_path, "0.21.4", "0.21.5")
    assert {item.kind for item in result.owed} == {"damaged"}
    assert (root.read_bytes(), profile.read_bytes()) == before


@pytest.mark.parametrize("start", [None, True])
def test_e5_existing_diagnostic_copy_mode_changes_only_on_proved_start(tmp_path, start):
    # v2026.8.13 hermes_cli/auth.py:1274-1285 copies the unreadable store with copy2;
    # an identical existing copy is only re-moded where a modeled START reaches it.
    auth = tmp_path / "auth.json"
    auth.write_bytes(b"{not json")
    auth.chmod(0o600)
    copy = tmp_path / "auth.json.corrupt"
    copy.write_bytes(b"{not json")
    copy.chmod(0o644)
    if S_IMODE(copy.stat().st_mode) != 0o644:
        pytest.skip("filesystem does not expose POSIX permission bits")
    execute(tmp_path, "0.21.4", "0.21.5", machine=replace(Machine.current(), platform=POSIX),
            modeled_start=start)
    assert copy.read_bytes() == b"{not json"
    assert S_IMODE(copy.stat().st_mode) == (0o600 if start else 0o644)


def test_e6_unknown_install_tree_containment_refuses_parent_chmod(tmp_path):
    # v2026.9.21 hermes_constants.py:868-886 refuses the install tree; an unknown
    # containment fact cannot authorise the parent chmod (P-6).
    home = tmp_path / "home"
    auth = home / "auth.json"
    put(auth, {"providers": {}, "credential_pool": {"anthropic": [{"id": "a", "priority": 4}]}})
    home.chmod(0o750)
    if S_IMODE(home.stat().st_mode) != 0o750:
        pytest.skip("filesystem does not expose POSIX permission bits")
    machine = replace(Machine.current(), platform=POSIX, inside_install_tree=lambda _: None)
    result, _ = execute(home, "0.21.3", "0.21.4", machine=machine, modeled_start=True)
    assert not result.owed
    assert json.loads(auth.read_bytes())["credential_pool"]["anthropic"][0]["priority"] == 0
    assert S_IMODE(auth.stat().st_mode) == 0o600
    assert S_IMODE(home.stat().st_mode) == 0o750


@pytest.mark.parametrize("alias", ["symlink", "hardlink"])
def test_c11_profile_aliasing_the_root_store_is_not_a_visit(tmp_path, alias):
    # v2026.9.21 G:596-603: a profile whose auth.json IS the root store is skipped.
    # Five real profiles with same-ID copies commute (freshest wins, G:297-307), so
    # the round is determinate; the alias must not count as a sixth member.
    def row(i):
        return {"id": "r", "source": "manual", "auth_type": "oauth", "priority": 0,
                "access_token": f"PLACEHOLDER-A{i}", "refresh_token": f"PLACEHOLDER-B{i}",
                "last_refresh": 10 + i}

    root = tmp_path / "auth.json"
    put(root, {"providers": {}, "credential_pool": {CODEX: [row(0)]}})
    for i in range(1, 6):
        doc = {"providers": {}, "credential_pool": {CODEX: [row(i)]}}
        put(tmp_path / "profiles" / f"p{i}" / "auth.json", doc)
    link = tmp_path / "profiles" / "alias" / "auth.json"
    link.parent.mkdir(parents=True)
    if alias == "symlink":
        link.symlink_to(root)
    else:
        os.link(root, link)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert view(root)["credential_pool"][CODEX][0]["last_refresh"] == 15
