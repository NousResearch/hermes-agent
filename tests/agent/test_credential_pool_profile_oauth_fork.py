"""Regression tests for #100339: cloned / borrowed single-use Anthropic OAuth
grants must never fork across profiles.

Real imports, real temp HERMES_HOME root + named profile, real auth.json I/O.
The Anthropic token endpoint is replaced at the ``urllib.request.urlopen``
boundary with genuine single-use semantics (a refresh token redeems once;
a second POST returns ``invalid_grant``).
"""
from __future__ import annotations

import errno
import io
import json
import os
import tempfile
import time
import urllib.error
import urllib.request

import pytest

from hermes_cli.auth_oauth_grants import SINGLE_USE_REFRESH_POOL_PROVIDERS


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    """Root HERMES_HOME with an expired-but-refreshable Anthropic pool row."""
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    # Keep host ~/.claude and host auth.json out of the picture.
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "fakehome"))
    for var in ("ANTHROPIC_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(root))
    # The pytest seat-belt in the root write-through compares the global path
    # against $HOME/.hermes/auth.json; our root is elsewhere, so writes go.
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]

    expired = int((time.time() - 3600) * 1000)
    store = {
        "version": 1,
        "providers": {},
        "credential_pool": {
            "anthropic": [{
                "id": "abc123", "label": "team-grant", "auth_type": "oauth",
                "priority": 0, "source": "manual:hermes_pkce",
                "access_token": "sk-ant-oat01-AT0", "refresh_token": "sk-ant-ort-RT0",
                "expires_at_ms": expired, "base_url": "https://api.anthropic.com",
            }],
            "openai": [{
                "id": "key001", "label": "static", "auth_type": "api_key",
                "priority": 0, "source": "manual", "access_token": "sk-static-key",
            }],
        },
    }
    (root / "auth.json").write_text(json.dumps(store))

    server = {"valid": {"sk-ant-ort-RT0"}, "spent": set(), "n": 0, "log": []}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        assert "oauth/token" in req.full_url
        body = req.data.decode()
        if req.get_header("Content-type", "").startswith("application/json"):
            rt = json.loads(body)["refresh_token"]
        else:
            from urllib.parse import parse_qsl
            rt = dict(parse_qsl(body))["refresh_token"]
        if rt in server["spent"] or rt not in server["valid"]:
            server["log"].append(("REUSE", rt))
            raise urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", {},
                io.BytesIO(b'{"error":"invalid_grant","error_description":"refresh_token_reused"}'),
            )
        server["n"] += 1
        server["spent"].add(rt)
        server["valid"].discard(rt)
        new_rt = f"sk-ant-ort-RT{server['n']}"
        server["valid"].add(new_rt)
        server["log"].append(("ROTATE", rt, new_rt))
        return _Resp(json.dumps({
            "access_token": f"sk-ant-oat01-AT{server['n']}",
            "refresh_token": new_rt, "expires_in": 28800, "token_type": "Bearer",
        }).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    def use(home):
        """Switch the process to *home* (root or a profile dir)."""
        monkeypatch.setenv("HERMES_HOME", str(home))
        hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
        import hermes_cli.auth as auth_mod
        auth_mod._global_auth_store_cache = None
        auth_mod._oauth_heal_clean_marks.clear()

    # Process-wide notice buffer: start each test clean.
    import hermes_cli.auth as _auth_mod
    _auth_mod._oauth_heal_notices.clear()
    _auth_mod._oauth_heal_clean_marks.clear()

    def pool_rows(home):
        p = home / "auth.json"
        if not p.exists():
            return None
        return (json.loads(p.read_text()).get("credential_pool") or {}).get("anthropic")

    return {"root": root, "server": server, "use": use, "rows": pool_rows}


def _profile(fleet, name, **kw):
    from hermes_cli.profiles import create_profile
    fleet["use"](fleet["root"])
    return create_profile(name, **kw)


# ── A. cloning never copies single-use OAuth grants ──────────────────────

def test_clone_all_strips_oauth_grant_but_keeps_api_keys(fleet):
    (fleet["root"] / ".anthropic_oauth.json").write_text(
        json.dumps({"accessToken": "sk-ant-oat01-AT0", "refreshToken": "sk-ant-ort-RT0", "expiresAt": 1})
    )
    pdir = _profile(fleet, "forge", clone_all=True)
    store = json.loads((pdir / "auth.json").read_text())
    assert "anthropic" not in store["credential_pool"], "OAuth grant was forked into the clone"
    assert store["credential_pool"]["openai"][0]["access_token"] == "sk-static-key"
    assert not (pdir / ".anthropic_oauth.json").exists()


def test_strip_helper_drops_device_code_blocks_and_reports(tmp_path):
    from hermes_cli.auth import strip_cloned_single_use_oauth_grants
    pdir = tmp_path / "p"
    pdir.mkdir()
    (pdir / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {"openai-codex": {"access_token": "a", "refresh_token": "r"}, "nous": {"agent_key": "k"}},
        "credential_pool": {
            "xai-oauth": [{"id": "x", "auth_type": "oauth", "access_token": "t", "refresh_token": "r"}],
            "anthropic": [
                {"id": "legacy", "access_token": "sk-ant-oat01-legacy"},  # no auth_type field
                {"id": "key", "auth_type": "api_key", "access_token": "sk-ant-api03-x"},
            ],
        },
    }))
    summary = strip_cloned_single_use_oauth_grants(pdir)
    store = json.loads((pdir / "auth.json").read_text())
    assert sorted(summary["pool"]) == ["anthropic", "xai-oauth"]
    assert summary["providers"] == ["openai-codex"]
    assert "xai-oauth" not in store["credential_pool"]
    assert [e["id"] for e in store["credential_pool"]["anthropic"]] == ["key"]
    assert "openai-codex" not in store["providers"] and "nous" in store["providers"]


def test_strip_helper_drops_cloned_nous_refresh_grant(tmp_path, fleet):
    """Nous refresh tokens rotate on use: a cloned pool row or providers block is a fork (#121649).

    agent_key-only nous rows carry no single-use grant and must survive both strip and heal.
    """
    from agent.credential_pool import load_pool
    from hermes_cli.auth import heal_forked_single_use_oauth_grants, strip_cloned_single_use_oauth_grants
    grant = {"access_token": "AT1", "refresh_token": "RT1", "agent_key": "AK"}
    root_store = json.loads((fleet["root"] / "auth.json").read_text())
    root_store["providers"]["nous"] = dict(grant)
    (fleet["root"] / "auth.json").write_text(json.dumps(root_store))
    pdir = _profile(fleet, "nousstrip")
    ak_row = {"id": "ak", "source": "device_code", "auth_type": "oauth", "agent_key": "PAK"}
    (pdir / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {"nous": dict(grant)},
        "credential_pool": {"nous": [dict(grant, id="n", source="device_code", auth_type="oauth"), ak_row]},
    }))
    summary = strip_cloned_single_use_oauth_grants(pdir)
    store = json.loads((pdir / "auth.json").read_text())
    assert (summary["pool"], summary["providers"]) == (["nous"], ["nous"])
    assert store["credential_pool"]["nous"] == [ak_row] and "nous" not in store["providers"]
    # Mixed shape: the surviving ak row keeps the profile "owning" nous, so the next load must
    # not re-seed root's single-use RT from the global-root providers fallback (fork again).
    fleet["use"](pdir)
    load_pool("nous")
    rows = json.loads((pdir / "auth.json").read_text())["credential_pool"]["nous"]
    assert all(row.get("refresh_token") != "RT1" for row in rows), rows

    # Heal: a fork living only in the providers block (flat nous tokens, shared RT) is dropped.
    (fleet["root"] / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": dict(grant)}}))
    kid = _profile(fleet, "nousfork")
    (kid / "auth.json").write_text(json.dumps({"version": 1, "providers": {"nous": dict(grant)}}))
    fleet["use"](kid)
    assert heal_forked_single_use_oauth_grants("nous")["providers_block"] is True
    assert "nous" not in json.loads((kid / "auth.json").read_text())["providers"]

    # Heal: an agent_key-only profile row that copied root's id (and looks "fresher") is not a
    # fork; heal_pool_rows must keep it rather than match it to root's refresh-bearing row.
    rrow = dict(grant, id="r1", source="device_code", auth_type="oauth",
                last_refresh="2026-01-01T00:00:00+00:00")
    (fleet["root"] / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"nous": [rrow]}}))
    akid = _profile(fleet, "nousakid")
    ak_copied = {"id": "r1", "source": "device_code", "auth_type": "oauth", "access_token": "",
                 "agent_key": "PAK", "last_refresh": "2026-06-01T00:00:00+00:00"}
    (akid / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"nous": [ak_copied]}}))
    fleet["use"](akid)
    heal_forked_single_use_oauth_grants("nous")
    assert json.loads((akid / "auth.json").read_text())["credential_pool"]["nous"] == [ak_copied]
    root_rows = json.loads((fleet["root"] / "auth.json").read_text())["credential_pool"]["nous"]
    assert [(r["id"], r.get("refresh_token"), r.get("agent_key")) for r in root_rows] == [("r1", "RT1", "AK")]


def test_strip_helper_is_a_noop_without_credentials(tmp_path):
    from hermes_cli.auth import strip_cloned_single_use_oauth_grants
    assert strip_cloned_single_use_oauth_grants(tmp_path) == {"pool": [], "providers": [], "files": []}


@pytest.mark.parametrize(
    "link",
    [
        lambda target, alias: alias.symlink_to(target),
        lambda target, alias: os.link(target, alias),
    ],
    ids=["symlink", "hardlink"],
)
def test_strip_helper_leaves_shared_root_auth_store_unchanged(fleet, link):
    """A shared auth store is one grant, not a cloned credential copy."""
    from hermes_cli.auth import strip_cloned_single_use_oauth_grants

    root = fleet["root"]
    _seed_codex_grant(root)
    before = (root / "auth.json").read_text()
    shared = _shared_profile(fleet, "shared", link=link)

    assert strip_cloned_single_use_oauth_grants(shared) == {
        "pool": [], "providers": [], "files": [],
    }
    assert (root / "auth.json").read_text() == before


def test_strip_helper_fails_closed_when_root_store_cannot_be_resolved(fleet, monkeypatch):
    """Credential hygiene must not mutate auth when store identity is unknown."""
    from hermes_cli.auth import strip_cloned_single_use_oauth_grants
    import hermes_constants

    root = fleet["root"]
    _seed_codex_grant(root)
    before = (root / "auth.json").read_text()
    shared = _shared_profile(
        fleet, "shared", link=lambda target, alias: alias.symlink_to(target))
    monkeypatch.setattr(
        hermes_constants, "get_default_hermes_root",
        lambda: (_ for _ in ()).throw(OSError("root unavailable")))

    assert strip_cloned_single_use_oauth_grants(shared) == {
        "pool": [], "providers": [], "files": [],
    }
    assert (root / "auth.json").read_text() == before


def test_strip_helper_fails_closed_when_store_identity_check_errors(fleet, monkeypatch):
    """A transient stat failure must not be interpreted as two stores."""
    from hermes_cli.auth import strip_cloned_single_use_oauth_grants

    root = fleet["root"]
    _seed_codex_grant(root)
    copied = _profile(fleet, "copied")
    (copied / "auth.json").write_text((root / "auth.json").read_text())
    before = (copied / "auth.json").read_text()
    monkeypatch.setattr(
        type(copied), "samefile",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("stat unavailable")))

    assert strip_cloned_single_use_oauth_grants(copied) == {
        "pool": [], "providers": [], "files": [],
    }
    assert (copied / "auth.json").read_text() == before


def test_first_profile_rotation_does_not_strand_root_or_siblings(fleet):
    from agent.credential_pool import load_pool

    forge = _profile(fleet, "forge")
    atlas = _profile(fleet, "atlas")

    fleet["use"](forge)
    sel = load_pool("anthropic").select()
    assert sel is not None and sel.access_token == "sk-ant-oat01-AT1"
    # The rotated pair landed in ROOT; forge did not grow a local copy.
    assert fleet["rows"](forge) is None
    assert fleet["rows"](fleet["root"])[0]["refresh_token"] == "sk-ant-ort-RT1"

    for home in (atlas, fleet["root"], forge):
        fleet["use"](home)
        sel = load_pool("anthropic").select()
        assert sel is not None and sel.access_token == "sk-ant-oat01-AT1", home
    assert [e[0] for e in fleet["server"]["log"]] == ["ROTATE"], fleet["server"]["log"]
    assert fleet["rows"](atlas) is None and fleet["rows"](forge) is None


def test_borrower_write_through_drops_root_non_object_rows(fleet):
    """The borrowed-root save keeps the "dropped the next time the pool is saved" promise."""
    from agent.credential_pool import load_pool

    root = fleet["root"]
    store = json.loads((root / "auth.json").read_text())
    store["credential_pool"]["anthropic"].insert(0, "junk-root-row")
    (root / "auth.json").write_text(json.dumps(store))
    forge = _profile(fleet, "forge")

    fleet["use"](forge)
    sel = load_pool("anthropic").select()
    assert sel is not None and sel.access_token == "sk-ant-oat01-AT1"
    rows = fleet["rows"](root)
    assert all(isinstance(r, dict) for r in rows), rows
    assert [r["refresh_token"] for r in rows] == ["sk-ant-ort-RT1"]
    assert fleet["rows"](forge) is None


def test_agent_init_resolver_sees_sibling_rotation(fleet):
    from agent.anthropic_credentials import resolve_anthropic_token
    from agent.credential_pool import load_pool

    forge = _profile(fleet, "forge")
    atlas = _profile(fleet, "atlas")
    fleet["use"](forge)
    load_pool("anthropic").select()
    fleet["use"](atlas)
    assert resolve_anthropic_token() == "sk-ant-oat01-AT1"


def test_borrowing_profile_load_pool_does_not_materialize_local_copy(fleet):
    from agent.credential_pool import load_pool

    fresh = _profile(fleet, "fresh")
    fleet["use"](fresh)
    pool = load_pool("anthropic")
    assert [e.id for e in pool.entries()] == ["abc123"]
    assert pool._borrowed_root_ids == {"abc123"}
    assert fleet["rows"](fresh) is None


def test_borrower_prune_never_deletes_root_singleton_grant(fleet, tmp_path):
    """Root's hermes_pkce row is seeded from ROOT's .anthropic_oauth.json; a
    profile without that file must not prune (and write-through-delete) it."""
    from agent.credential_pool import load_pool

    root = fleet["root"]
    (root / ".anthropic_oauth.json").write_text(json.dumps({
        "accessToken": "sk-ant-oat01-AT0", "refreshToken": "sk-ant-ort-RT0",
        "expiresAt": int((time.time() - 3600) * 1000),
    }))
    store = json.loads((root / "auth.json").read_text())
    store["active_provider"] = "anthropic"
    del store["credential_pool"]["anthropic"]
    (root / "auth.json").write_text(json.dumps(store))
    fleet["use"](root)
    root_rows = [e for e in load_pool("anthropic").entries()]
    assert [e.source for e in root_rows] == ["hermes_pkce"]

    kid = _profile(fleet, "kid")
    fleet["use"](kid)
    pool = load_pool("anthropic")
    assert [e.source for e in pool.entries()] == ["hermes_pkce"], "borrowed root grant was pruned"
    assert fleet["rows"](root) and fleet["rows"](root)[0]["source"] == "hermes_pkce"
    assert fleet["rows"](kid) is None

    # Rotating from the profile commits BOTH the pool row and the singleton at ROOT.
    sel = pool.select()
    assert sel is not None and sel.access_token == "sk-ant-oat01-AT1"
    assert json.loads((root / ".anthropic_oauth.json").read_text())["refreshToken"] == "sk-ant-ort-RT1"
    assert not (kid / ".anthropic_oauth.json").exists()
    assert fleet["rows"](root)[0]["refresh_token"] == "sk-ant-ort-RT1"


def test_profile_auth_add_owns_only_its_own_rows(fleet):
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

    kid = _profile(fleet, "kid")
    fleet["use"](kid)
    pool = load_pool("anthropic")
    pool.add_entry(PooledCredential(
        provider="anthropic", id="own001", label="mine", auth_type=AUTH_TYPE_OAUTH,
        priority=0, source="manual:hermes_pkce", access_token="sk-ant-oat01-MINE",
        refresh_token="rt-mine",
    ))
    assert [e["id"] for e in fleet["rows"](kid)] == ["own001"], "borrowed root row was copied into the profile"
    assert [e["id"] for e in fleet["rows"](fleet["root"])] == ["abc123"]


@pytest.mark.parametrize("provider", sorted(SINGLE_USE_REFRESH_POOL_PROVIDERS))
def test_profile_fresh_add_with_no_login_anywhere_lands_in_the_profile(fleet, provider):
    """#103694: with no rows in root or the profile, a login made inside the
    profile is the profile's own credential. It must be readable afterwards,
    and root must be left exactly as it was."""
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

    root_file = fleet["root"] / "auth.json"
    store = json.loads(root_file.read_text())
    store["credential_pool"].pop(provider, None)
    root_file.write_text(json.dumps(store))
    kid = _profile(fleet, "kid")
    root_before = root_file.read_bytes()

    fleet["use"](kid)
    load_pool(provider).add_entry(PooledCredential(
        provider=provider, id="fresh1", label="mine", auth_type=AUTH_TYPE_OAUTH, priority=0,
        source="manual:device_code", access_token="at-fresh", refresh_token="rt-fresh",
    ))

    assert "fresh1" in [e.id for e in load_pool(provider).entries()]
    assert "fresh1" in [r["id"] for r in json.loads((kid / "auth.json").read_text())["credential_pool"][provider]]
    assert root_file.read_bytes() == root_before


@pytest.mark.parametrize("root_rows", [[], [{
    "id": "rootkey", "label": "root-key", "auth_type": "api_key", "priority": 0,
    "source": "manual", "access_token": "root-api-key"}]], ids=["root_pool_empty", "root_api_key_row"])
def test_anthropic_auth_add_survives_the_next_load_beside_a_root_singleton(fleet: dict, root_rows: list) -> None:
    """``auth add anthropic`` saves a ``manual:hermes_pkce`` row, which the pool owns. When root's
    login lives only in its ``.anthropic_oauth.json``, the next load must not take that row for a
    copy of root's file: it stays in the profile, and root's file is left as it was."""
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

    root = fleet["root"]
    store = json.loads((root / "auth.json").read_text(encoding="utf-8"))
    store["credential_pool"]["anthropic"] = root_rows
    (root / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    singleton = root / ".anthropic_oauth.json"
    singleton.write_text(json.dumps({
        "accessToken": "at-root", "refreshToken": "rt-root", "expiresAt": int((time.time() - 3600) * 1000),
    }), encoding="utf-8")
    singleton_before = singleton.read_bytes()
    kid = _profile(fleet, "kid")

    fleet["use"](kid)
    load_pool("anthropic").add_entry(PooledCredential(
        provider="anthropic", id="kid001", label="mine", auth_type=AUTH_TYPE_OAUTH, priority=0,
        source="manual:hermes_pkce", access_token="at-kid", refresh_token="rt-kid",
        expires_at_ms=int((time.time() + 8 * 3600) * 1000),
    ))
    assert [r["id"] for r in fleet["rows"](kid)] == ["kid001"]

    fleet["use"](kid)  # a later process
    assert "kid001" in [e.id for e in load_pool("anthropic").entries()]
    assert [r["id"] for r in fleet["rows"](kid)] == ["kid001"]
    assert singleton.read_bytes() == singleton_before


@pytest.mark.parametrize("provider,root_login", [
    ("nous", {"access_token": "at-root", "refresh_token": "rt-root", "agent_key": "ak-root"}),
    ("openai-codex", {"tokens": {"access_token": "at-root", "refresh_token": "rt-root"}}),
    ("xai-oauth", {"tokens": {"access_token": "at-root", "refresh_token": "rt-root"}}),
], ids=["nous", "openai-codex", "xai-oauth"])
def test_profile_auth_add_never_copies_roots_provider_login(fleet: dict, provider: str, root_login: dict) -> None:
    """Root's login may live only in ``providers.<id>``, with no pool rows yet. A profile sees it
    through the root fallback; neither the profile's first ``auth add`` nor a later load may write
    that single-use refresh token into the profile's store."""
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

    root_file = fleet["root"] / "auth.json"
    store = json.loads(root_file.read_text(encoding="utf-8"))
    store["credential_pool"].pop(provider, None)
    store["providers"][provider] = root_login
    root_file.write_text(json.dumps(store), encoding="utf-8")
    kid = _profile(fleet, "kid")

    fleet["use"](kid)
    load_pool(provider).add_entry(PooledCredential(
        provider=provider, id="mine01", label="mine", auth_type=AUTH_TYPE_OAUTH, priority=0,
        source="manual:device_code", access_token="at-mine", refresh_token="rt-mine",
    ))
    assert "rt-root" not in (kid / "auth.json").read_text(encoding="utf-8")

    fleet["use"](kid)  # a later process
    assert "mine01" in [e.id for e in load_pool(provider).entries()]
    assert "rt-root" not in (kid / "auth.json").read_text(encoding="utf-8")


def test_auth_add_never_reports_added_for_a_row_the_store_did_not_keep(fleet, monkeypatch, capsys):
    """"Added" is printed only for a credential the store holds afterwards."""
    from argparse import Namespace

    from agent import credential_pool
    from hermes_cli.auth_commands import auth_add_command

    monkeypatch.setattr(credential_pool, "write_credential_pool", lambda *a, **kw: [])
    with pytest.raises(SystemExit, match="not saved"):
        auth_add_command(Namespace(
            provider="openrouter", auth_type="api-key", api_key="sk-or-v1-new", label="new", priority=None,
        ))
    assert "Added" not in capsys.readouterr().out


def test_classic_mode_persist_is_unchanged(fleet):
    from agent.credential_pool import load_pool

    fleet["use"](fleet["root"])
    sel = load_pool("anthropic").select()
    assert sel is not None and sel.access_token == "sk-ant-oat01-AT1"
    assert fleet["rows"](fleet["root"])[0]["refresh_token"] == "sk-ant-ort-RT1"


@pytest.mark.parametrize("profile,err,refused", [
    ("forge", errno.EACCES, "create"), (None, errno.ENOSPC, "create"),
    ("forge", errno.EACCES, "singleton"), (None, errno.EACCES, "singleton"), (None, errno.ENOSPC, "fsync")])
def test_refresh_never_spends_a_token_the_owning_store_cannot_save(fleet, monkeypatch, tmp_path, profile, err, refused):
    """#162931 / #151973: no refresh POST when a file the rotation saves cannot be staged: root's store (for a
    borrowed row), the singleton a hermes_pkce rotation also writes, or a disk that takes the file only."""
    from agent.credential_pool import load_pool

    home, refused_dir = (_profile(fleet, profile) if profile else fleet["root"]), fleet["root"]
    if refused == "singleton":  # the pool store stays writable; the singleton's directory does not
        refused_dir = tmp_path / "singleton"
        refused_dir.mkdir()
        store = json.loads((fleet["root"] / "auth.json").read_text())
        row = store["credential_pool"]["anthropic"][0]
        row["source"] = "hermes_pkce"
        (fleet["root"] / "auth.json").write_text(json.dumps(store))
        (refused_dir / ".anthropic_oauth.json").write_text(json.dumps(
            {"accessToken": row["access_token"], "refreshToken": row["refresh_token"], "expiresAt": row["expires_at_ms"]}))
        for name in ("_root_hermes_oauth_file", "_get_hermes_oauth_file"):  # borrowed / own row's singleton
            monkeypatch.setattr(f"agent.anthropic_credentials.{name}", lambda: refused_dir / ".anthropic_oauth.json")
    before, mkstemp, fsync = fleet["rows"](fleet["root"]), tempfile.mkstemp, os.fsync

    def no_create(*a, **kw):
        if os.path.samefile(kw.get("dir") or ".", refused_dir):
            raise OSError(err, os.strerror(err))
        return mkstemp(*a, **kw)

    def disk_full(fd):
        raise OSError(err, os.strerror(err))

    monkeypatch.setattr(*((os, "fsync", disk_full) if refused == "fsync" else (tempfile, "mkstemp", no_create)))
    fleet["use"](home)
    assert load_pool("anthropic").select() is None
    assert fleet["server"]["log"] == [] and fleet["rows"](fleet["root"]) == before
    monkeypatch.setattr(tempfile, "mkstemp", mkstemp)
    monkeypatch.setattr(os, "fsync", fsync)
    fleet["use"](fleet["root"])
    assert load_pool("anthropic").select() is not None  # the kept token still works
    assert [e[0] for e in fleet["server"]["log"]] == ["ROTATE"]
    assert not list(fleet["root"].glob(".auth_*"))


# ── C. one-time heal for installs that ALREADY forked the grant ──────────
#
# Fleets created on pre-fix code hold profile-local copies of the root grant
# (verbatim --clone-all, or the old borrowed-persist). The heal runs inside
# the profile's load_pool(): consolidate to ROOT (freshest rotation wins),
# strip the profile copy, borrow root from then on.

def _fork(fleet, name, *, rotated_to=None):
    """Create *name* with a pre-fix style verbatim copy of root's auth.json.

    ``rotated_to=N`` makes the copy the LIVE pair (RT<N>, spent RT0 server-side)
    to emulate a profile that already refreshed on the old code.
    """
    pdir = _profile(fleet, name)
    pdir.mkdir(parents=True, exist_ok=True)
    store = json.loads((fleet["root"] / "auth.json").read_text())
    if rotated_to is not None:
        row = store["credential_pool"]["anthropic"][0]
        row["access_token"] = f"sk-ant-oat01-AT{rotated_to}"
        row["refresh_token"] = f"sk-ant-ort-RT{rotated_to}"
        row["expires_at_ms"] = int((time.time() - 60) * 1000)  # newer, still expired
        srv = fleet["server"]
        srv["spent"].add("sk-ant-ort-RT0")
        srv["valid"].discard("sk-ant-ort-RT0")
        srv["valid"].add(f"sk-ant-ort-RT{rotated_to}")
        srv["n"] = rotated_to
    (pdir / "auth.json").write_text(json.dumps(store))
    return pdir


def test_heal_consolidates_existing_forks_to_the_live_copy(fleet, caplog):
    """root + atlas hold spent RT0; forge already rotated to RT1 on old code."""
    import logging
    from agent.credential_pool import load_pool

    forge = _fork(fleet, "forge", rotated_to=1)
    atlas = _fork(fleet, "atlas")
    assert fleet["rows"](forge)[0]["refresh_token"] == "sk-ant-ort-RT1"
    assert fleet["rows"](atlas)[0]["refresh_token"] == "sk-ant-ort-RT0"

    with caplog.at_level(logging.INFO, logger="hermes_cli.auth"):
        fleet["use"](forge)
        sel = load_pool("anthropic").select()
    assert sel is not None and sel.access_token == "sk-ant-oat01-AT2"
    # forge's live pair was adopted by ROOT, then rotated there; forge holds nothing.
    assert fleet["rows"](forge) is None
    assert fleet["rows"](fleet["root"])[0]["refresh_token"] == "sk-ant-ort-RT2"
    assert fleet["rows"](fleet["root"])[0]["id"] == "abc123"
    healed = [r.message for r in caplog.records if "consolidated forked anthropic OAuth grant" in r.message]
    assert len(healed) == 1 and "profile forge" in healed[0] and "root updated" in healed[0]

    for home in (atlas, fleet["root"], forge):
        fleet["use"](home)
        sel = load_pool("anthropic").select()
        assert sel is not None and sel.access_token == "sk-ant-oat01-AT2", home
    assert fleet["rows"](atlas) is None and fleet["rows"](forge) is None
    # Exactly one rotation by us (RT1 -> RT2); the spent RT0 was never replayed.
    assert [e[0] for e in fleet["server"]["log"]] == ["ROTATE"], fleet["server"]["log"]
    # API-key rows in the profiles were not touched.
    for home in (forge, atlas):
        store = json.loads((home / "auth.json").read_text())
        assert store["credential_pool"]["openai"][0]["access_token"] == "sk-static-key"


def test_heal_is_idempotent_and_logs_once(fleet, caplog):
    import logging
    from agent.credential_pool import load_pool
    from hermes_cli.auth import consume_oauth_heal_notices, heal_forked_single_use_oauth_grants

    kid = _fork(fleet, "kid")
    fleet["use"](kid)
    with caplog.at_level(logging.INFO, logger="hermes_cli.auth"):
        load_pool("anthropic")
        assert fleet["rows"](kid) is None
        notices = consume_oauth_heal_notices()
        assert len(notices) == 1 and "profile kid" in notices[0]
        root_before = (fleet["root"] / "auth.json").read_text()
        # Second and third loads: nothing to do, nothing written, nothing logged.
        assert heal_forked_single_use_oauth_grants("anthropic") is None
        load_pool("anthropic")
    assert consume_oauth_heal_notices() == []
    assert (fleet["root"] / "auth.json").read_text() == root_before
    assert sum("consolidated forked" in r.message for r in caplog.records) == 1


def test_heal_never_deletes_the_only_surviving_copy(fleet):
    """Root lost its grant (user ran `hermes auth remove` at root); the profile's
    copy is the only one left — and an independent second account stays put."""
    from agent.credential_pool import load_pool

    kid = _fork(fleet, "kid", rotated_to=1)
    store = json.loads((fleet["root"] / "auth.json").read_text())
    del store["credential_pool"]["anthropic"]
    (fleet["root"] / "auth.json").write_text(json.dumps(store))

    fleet["use"](kid)
    sel = load_pool("anthropic").select()
    assert sel is not None and sel.access_token == "sk-ant-oat01-AT2"
    assert fleet["rows"](kid) and fleet["rows"](kid)[0]["refresh_token"] == "sk-ant-ort-RT2"
    assert "anthropic" not in (json.loads((fleet["root"] / "auth.json").read_text())["credential_pool"])


@pytest.mark.parametrize("shape", ["pool", "provider"])
@pytest.mark.parametrize("claims", [True, False])
def test_heal_preserves_independent_grants_for_same_account(fleet, shape, claims):
    """An account can have independent device logins; identity is not lineage."""
    import base64
    from hermes_cli.auth import heal_forked_single_use_oauth_grants

    def pair(tag):
        payload = base64.urlsafe_b64encode(json.dumps({
            "sub": "same-account", "exp": int(time.time()) + 3600, "jti": tag,
        }).encode()).decode().rstrip("=")
        return {"access_token": "h." + payload + ".s" if claims else tag,
                "refresh_token": "independent-" + tag}

    def store(tag):
        tokens = pair(tag)
        if shape == "provider":
            return {"version": 1, "providers": {"openai-codex": {"tokens": tokens}}}
        return {"version": 1, "providers": {}, "credential_pool": {"openai-codex": [{
            "id": tag, "auth_type": "oauth", "source": "manual:device_code", **tokens,
        }]}}

    root = fleet["root"] / "auth.json"
    kid = _profile(fleet, "independent")
    kid.mkdir(parents=True, exist_ok=True)
    profile = kid / "auth.json"
    root.write_text(json.dumps(store("root-grant")))
    profile.write_text(json.dumps(store("profile-grant")))
    before = (root.read_bytes(), profile.read_bytes())
    fleet["use"](kid)
    assert heal_forked_single_use_oauth_grants("openai-codex") is None
    assert (root.read_bytes(), profile.read_bytes()) == before
    if claims:
        from agent.credential_pool import load_pool
        for _ in range(3):
            selected = load_pool("openai-codex").select()
            assert selected is not None
            assert selected.refresh_token == "independent-profile-grant"
        assert root.read_bytes() == before[0]


def test_heal_rotated_fork_moves_provider_block_with_the_pool_row(fleet):
    """Copied pool-row id proves the fork even after both sides rotated past token equality.

    Root's load_pool() re-seeds its device_code row FROM providers.<id>.tokens, so root's block
    must carry the fresher pair too or the next root load resurrects the spent one.
    """
    from agent.credential_pool import load_pool
    from hermes_cli.auth import heal_forked_single_use_oauth_grants

    def store(tag, exp_off):
        tokens = {"access_token": "at-" + tag, "refresh_token": "rt-" + tag}
        issued = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + exp_off - 3600))
        return {"version": 1,
                "providers": {"openai-codex": {"tokens": tokens, "last_refresh": issued}},
                "credential_pool": {"openai-codex": [{
                    "id": "shared-id", "auth_type": "oauth", "source": "device_code", **tokens,
                    "expires_at_ms": int((time.time() + exp_off) * 1000)}]}}

    root = fleet["root"] / "auth.json"
    kid = _profile(fleet, "rotated")
    kid.mkdir(parents=True, exist_ok=True)
    root.write_text(json.dumps(store("old", 100)))
    (kid / "auth.json").write_text(json.dumps(store("new", 3600)))
    fleet["use"](kid)
    assert heal_forked_single_use_oauth_grants("openai-codex")["adopted"] is True
    r, p = json.loads(root.read_text()), json.loads((kid / "auth.json").read_text())
    assert r["credential_pool"]["openai-codex"][0]["refresh_token"] == "rt-new"
    assert r["providers"]["openai-codex"]["tokens"]["refresh_token"] == "rt-new"
    assert "openai-codex" not in p["providers"]
    assert "openai-codex" not in p.get("credential_pool", {})
    fleet["use"](fleet["root"])
    assert {e.refresh_token for e in load_pool("openai-codex").entries()} == {"rt-new"}


def test_heal_keeps_the_later_issued_fork_even_when_it_expires_sooner(fleet):
    """A later rotation can carry a shorter access TTL; issue time, not expiry, names the live pair."""
    from hermes_cli.auth import heal_forked_single_use_oauth_grants

    def store(tag, issued_off, ttl):
        tokens = {"access_token": "at-" + tag, "refresh_token": "rt-" + tag}
        issued = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + issued_off))
        return {"version": 1,
                "providers": {"openai-codex": {"tokens": tokens, "last_refresh": issued}},
                "credential_pool": {"openai-codex": [{
                    "id": "shared-id", "auth_type": "oauth", "source": "device_code", **tokens,
                    "last_refresh": issued,
                    "expires_at_ms": int((time.time() + issued_off + ttl) * 1000)}]}}

    root = fleet["root"] / "auth.json"
    kid = _profile(fleet, "short-ttl")
    kid.mkdir(parents=True, exist_ok=True)
    root.write_text(json.dumps(store("old", -600, 3600)))      # spent: issued first, expires last
    (kid / "auth.json").write_text(json.dumps(store("new", -5, 900)))
    fleet["use"](kid)
    assert heal_forked_single_use_oauth_grants("openai-codex")["adopted"] is True
    r = json.loads(root.read_text())
    assert r["credential_pool"]["openai-codex"][0]["refresh_token"] == "rt-new"
    assert r["providers"]["openai-codex"]["tokens"]["refresh_token"] == "rt-new"


def test_heal_leaves_a_different_account_alone(fleet):
    """A profile row whose JWT identity names ANOTHER account is not root's grant."""
    import base64
    from agent.credential_pool import load_pool

    def jwt(sub):
        payload = base64.urlsafe_b64encode(json.dumps({"sub": sub, "exp": int(time.time()) + 3600}).encode()).rstrip(b"=")
        return "h." + payload.decode() + ".s"

    root_store = json.loads((fleet["root"] / "auth.json").read_text())
    root_store["credential_pool"]["xai-oauth"] = [{
        "id": "rootx", "auth_type": "oauth", "priority": 0, "source": "manual:device_code",
        "access_token": jwt("alice"), "refresh_token": "xr-alice",
    }]
    (fleet["root"] / "auth.json").write_text(json.dumps(root_store))
    kid = _profile(fleet, "kid")
    kid.mkdir(parents=True, exist_ok=True)
    (kid / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {},
        "credential_pool": {"xai-oauth": [
            {"id": "kidx", "auth_type": "oauth", "priority": 0, "source": "manual:device_code",
             "access_token": jwt("bob"), "refresh_token": "xr-bob"},
            {"id": "kidk", "auth_type": "api_key", "priority": 1, "source": "manual",
             "access_token": "xai-static"},
        ]},
    }))
    fleet["use"](kid)
    load_pool("xai-oauth")
    rows = (json.loads((kid / "auth.json").read_text())["credential_pool"])["xai-oauth"]
    assert [r["id"] for r in rows] == ["kidx", "kidk"]
    assert json.loads((fleet["root"] / "auth.json").read_text())["credential_pool"]["xai-oauth"][0]["refresh_token"] == "xr-alice"


def test_heal_pkce_singleton_shape_commits_live_pair_to_root_singleton(fleet):
    """`hermes auth` PKCE shape: root + profile each have .anthropic_oauth.json +
    a hermes_pkce-seeded row; the profile's copy is the rotated (live) one."""
    from agent.credential_pool import load_pool

    root = fleet["root"]
    store = json.loads((root / "auth.json").read_text())
    store["active_provider"] = "anthropic"
    del store["credential_pool"]["anthropic"]
    (root / "auth.json").write_text(json.dumps(store))
    (root / ".anthropic_oauth.json").write_text(json.dumps({
        "accessToken": "sk-ant-oat01-AT0", "refreshToken": "sk-ant-ort-RT0",
        "expiresAt": int((time.time() - 3600) * 1000),
    }))
    fleet["use"](root)
    load_pool("anthropic")  # seeds root's hermes_pkce row from the singleton

    kid = _profile(fleet, "kid")
    kid.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(root / "auth.json", kid / "auth.json")
    (kid / ".anthropic_oauth.json").write_text(json.dumps({
        "accessToken": "sk-ant-oat01-AT1", "refreshToken": "sk-ant-ort-RT1",
        "expiresAt": int((time.time() - 60) * 1000),
    }))
    kstore = json.loads((kid / "auth.json").read_text())
    kstore["credential_pool"]["anthropic"][0].update(
        access_token="sk-ant-oat01-AT1", refresh_token="sk-ant-ort-RT1",
        expires_at_ms=int((time.time() - 60) * 1000),
    )
    (kid / "auth.json").write_text(json.dumps(kstore))
    srv = fleet["server"]
    srv["spent"].add("sk-ant-ort-RT0"); srv["valid"] = {"sk-ant-ort-RT1"}; srv["n"] = 1

    fleet["use"](kid)
    sel = load_pool("anthropic").select()
    assert sel is not None and sel.access_token == "sk-ant-oat01-AT2"
    assert not (kid / ".anthropic_oauth.json").exists()
    assert fleet["rows"](kid) is None
    assert json.loads((root / ".anthropic_oauth.json").read_text())["refreshToken"] == "sk-ant-ort-RT2"
    fleet["use"](root)
    sel = load_pool("anthropic").select()
    assert sel is not None and sel.access_token == "sk-ant-oat01-AT2"
    assert [e[0] for e in srv["log"]] == ["ROTATE"], srv["log"]


def test_heal_is_a_noop_in_classic_mode(fleet):
    from hermes_cli.auth import heal_forked_single_use_oauth_grants
    fleet["use"](fleet["root"])
    before = (fleet["root"] / "auth.json").read_text()
    assert heal_forked_single_use_oauth_grants("anthropic") is None
    assert (fleet["root"] / "auth.json").read_text() == before


# ── C. a SHARED root store is not a fork (#101356) ───────────────────────

def _seed_codex_grant(root):
    """Give the root store an openai-codex pool row AND a providers block."""
    fresh = int((time.time() + 3600) * 1000)
    store = json.loads((root / "auth.json").read_text())
    store["credential_pool"]["openai-codex"] = [{
        "id": "cdx001", "label": "codex", "auth_type": "oauth", "priority": 0,
        "source": "manual:device_code", "access_token": "cdx-AT0",
        "refresh_token": "cdx-RT0", "expires_at_ms": fresh,
    }]
    store["providers"]["openai-codex"] = {
        "tokens": {"access_token": "cdx-AT0", "refresh_token": "cdx-RT0", "expires_at_ms": fresh},
        "last_refresh": fresh / 1000.0,
    }
    (root / "auth.json").write_text(json.dumps(store))


def _link_same_file(target, alias):
    """Make ``alias`` the SAME store as ``target``: a symlink where the host
    permits one, a hardlink where it does not (Windows without SeCreateSymbolicLink
    privilege raises WinError 1314). Both flavors are one file — the heal contract
    (``_is_same_auth_store``) is ``samefile``/resolved-path equality, not the link
    flavor, so the test exercises the same contract on either host."""
    try:
        alias.symlink_to(target)
    except (OSError, NotImplementedError):
        if alias.is_symlink() or alias.exists():
            alias.unlink()
        os.link(target, alias)


def _shared_profile(fleet, name, *, link=_link_same_file):
    """Profile whose auth.json IS the root store (``link`` makes the alias)."""
    pdir = _profile(fleet, name)
    pdir.mkdir(parents=True, exist_ok=True)
    alias = pdir / "auth.json"
    if alias.is_symlink() or alias.exists():
        alias.unlink()
    link(fleet["root"] / "auth.json", alias)
    return pdir


def test_heal_skips_profile_auth_json_symlinked_to_the_root_store(fleet):
    """#101356: `ln -s ~/.hermes/auth.json <profile>/auth.json` shares ONE store.
    Both sides of the consolidation read the same file, so every row looks like
    a fork of itself — healing would strip the shared grant through the link."""
    from hermes_cli.auth import consume_oauth_heal_notices, heal_forked_single_use_oauth_grants

    root = fleet["root"]
    _seed_codex_grant(root)
    before = (root / "auth.json").read_text()

    shared = _shared_profile(fleet, "shared", link=lambda target, alias: alias.symlink_to(target))
    fleet["use"](shared)

    assert heal_forked_single_use_oauth_grants("openai-codex") is None
    assert (root / "auth.json").read_text() == before
    assert (shared / "auth.json").is_symlink()
    assert consume_oauth_heal_notices() == []
    store = json.loads((root / "auth.json").read_text())
    assert [r["id"] for r in store["credential_pool"]["openai-codex"]] == ["cdx001"]
    assert store["providers"]["openai-codex"]["tokens"]["refresh_token"] == "cdx-RT0"


def test_heal_skips_profile_auth_json_hardlinked_to_the_root_store(fleet):
    """Same class as the symlink: a hardlink resolves to a different name but
    is the same inode, so it is still one store, not a forked copy."""
    from hermes_cli.auth import heal_forked_single_use_oauth_grants

    root = fleet["root"]
    _seed_codex_grant(root)
    before = (root / "auth.json").read_text()

    shared = _shared_profile(fleet, "twin", link=lambda target, alias: os.link(target, alias))
    fleet["use"](shared)

    assert heal_forked_single_use_oauth_grants("openai-codex") is None
    assert (root / "auth.json").read_text() == before
    assert (shared / "auth.json").samefile(root / "auth.json")


def test_heal_leaves_an_aliased_anthropic_singleton_alone(fleet):
    """Separate auth.jsons but a profile `.anthropic_oauth.json` symlinked to
    root's: one shared grant, not a fork. The heal must not self-compare it
    or unlink the alias (#101356 sibling site)."""
    from hermes_cli.auth import heal_forked_single_use_oauth_grants

    root = fleet["root"]
    (root / ".anthropic_oauth.json").write_text(json.dumps({
        "accessToken": "AT-shared", "refreshToken": "RT-shared",
        "expiresAt": int((time.time() + 3600) * 1000),
    }))
    kid = _profile(fleet, "kid")
    kid.mkdir(parents=True, exist_ok=True)
    (kid / "auth.json").write_text(json.dumps({"providers": {}, "credential_pool": {}}))
    (kid / ".anthropic_oauth.json").symlink_to(root / ".anthropic_oauth.json")
    before = (root / ".anthropic_oauth.json").read_text()

    fleet["use"](kid)
    assert heal_forked_single_use_oauth_grants("anthropic") is None
    assert (kid / ".anthropic_oauth.json").is_symlink()
    assert (root / ".anthropic_oauth.json").read_text() == before




# ── E. the clean mark outlives the process ──────────────────────────────
#
# The in-memory mark only silences the heal for one process, so every fresh
# `hermes` invocation re-paid its two nested EXCLUSIVE auth-store locks to
# rediscover a store it had already cleared. Persisting the mark removes that,
# but a mark that outlives the process must also invalidate on anything the
# heal reads -- including the ROOT store, which the in-memory fingerprint
# could safely ignore precisely because it died with the process.

def _new_process(auth_mod):
    """Simulate a fresh `hermes` invocation: in-memory state gone, disk kept."""
    auth_mod._oauth_heal_clean_marks.clear()
    auth_mod._global_auth_store_cache = None




def _kid_with_api_key_only(fleet, name="kid"):
    """Profile whose store exists and is genuinely fork-free, so the heal has
    to run its locked body to find that out (not the no-files fast path)."""
    pdir = _profile(fleet, name)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {},
        "credential_pool": {"openai": [{
            "id": "k1", "label": "static", "auth_type": "api_key",
            "priority": 0, "source": "manual", "access_token": "sk-local",
        }]},
    }))
    return pdir




def test_persisted_mark_still_re_heals_when_the_root_store_gains_a_grant(fleet):
    """The mark may not outlive the facts. Root acquiring a counterpart turns
    a row the heal deliberately KEPT into a fork it must strip -- with the
    profile's own files untouched, so only root's stamp can catch it."""
    import hermes_cli.auth as auth_mod
    from hermes_cli import auth_oauth_grants as grants

    root = fleet["root"]
    store = json.loads((root / "auth.json").read_text())
    store["credential_pool"].pop("anthropic")
    (root / "auth.json").write_text(json.dumps(store))

    kid = _kid_with_api_key_only(fleet, "kid2")
    fork = {
        "id": "abc123", "label": "team-grant", "auth_type": "oauth",
        "priority": 0, "source": "manual:hermes_pkce",
        "access_token": "sk-ant-oat01-AT0", "refresh_token": "sk-ant-ort-RT0",
        "expires_at_ms": int((time.time() + 3600) * 1000),
        "base_url": "https://api.anthropic.com",
    }
    kid_store = json.loads((kid / "auth.json").read_text())
    kid_store["credential_pool"]["anthropic"] = [dict(fork)]
    (kid / "auth.json").write_text(json.dumps(kid_store))

    fleet["use"](kid)
    assert auth_mod.heal_forked_single_use_oauth_grants("anthropic") is None
    assert fleet["rows"](kid), "the only surviving copy must not be stripped"
    marked = grants._oauth_heal_clean_mark_path().read_text()

    store["credential_pool"]["anthropic"] = [dict(fork)]
    (root / "auth.json").write_text(json.dumps(store))
    _new_process(auth_mod)
    assert auth_mod.heal_forked_single_use_oauth_grants("anthropic") is not None, (
        "the persisted mark skipped a heal that had become necessary")
    assert not fleet["rows"](kid), "the fork survived in the profile store"

    # A heal that actually did work writes no mark, so the one on disk is now
    # stale -- it describes the pre-heal files and can no longer match. The
    # next process re-checks, finds the store clean, and re-stamps.
    _new_process(auth_mod)
    assert auth_mod.heal_forked_single_use_oauth_grants("anthropic") is None
    assert grants._oauth_heal_clean_mark_path().read_text() != marked



# ── G. token generation is the authority boundary (#120815) ─────────────

@pytest.mark.parametrize("borrowed", [False, True], ids=["owned-rows", "borrowed-root-rows"])
def test_stale_terminal_verdict_cannot_kill_peer_token_generation(fleet, borrowed):
    from agent.credential_pool import STATUS_DEAD, STATUS_EXHAUSTED, load_pool

    fleet["use"](_profile(fleet, "stale-dead") if borrowed else fleet["root"])
    stale, stale_billing, peer = load_pool("anthropic"), load_pool("anthropic"), load_pool("anthropic")
    stale_adopter = load_pool("anthropic")
    assert peer.try_refresh_matching(credential_id="abc123").refresh_token == "sk-ant-ort-RT1"
    # An ordinary flush whose pair already matches disk must not re-hydrate the live object.
    live = peer._entries[0]
    peer._persist()
    assert peer._entries[0] is live
    # A stale writer's _adopt hands back the post-persist entry carrying the peer's pair.
    adopted = stale_adopter._adopt(stale_adopter._entries[0], last_status=None)
    assert adopted.refresh_token == "sk-ant-ort-RT1" and adopted is stale_adopter._entries[0]

    stale.mark_exhausted_and_rotate(
        status_code=401, credential_id="abc123",
        error_context={"reason": "invalid_grant", "message": "refresh token already used"},
    )

    row = fleet["rows"](fleet["root"])[0]
    assert row["refresh_token"] == "sk-ant-ort-RT1"
    assert row.get("last_status") != STATUS_DEAD
    selected = stale.select()
    assert selected is not None and selected.refresh_token == "sk-ant-ort-RT1"

    # Only the terminal verdict is scoped to the old pair: a later account-wide
    # billing 402 from another still-stale writer applies to the rotated pair.
    stale_billing.mark_exhausted_and_rotate(status_code=402, credential_id="abc123")
    row = fleet["rows"](fleet["root"])[0]
    assert row["refresh_token"] == "sk-ant-ort-RT1"
    assert row["last_status"] == STATUS_EXHAUSTED


def test_terminal_verdict_for_current_token_generation_still_persists(fleet):
    from agent.credential_pool import STATUS_DEAD, load_pool

    fleet["use"](fleet["root"])
    pool = load_pool("anthropic")
    pool.mark_exhausted_and_rotate(
        status_code=401, credential_id="abc123",
        error_context={"reason": "invalid_grant", "message": "refresh token already used"},
    )

    row = fleet["rows"](fleet["root"])[0]
    assert row["refresh_token"] == "sk-ant-ort-RT0"
    assert row["last_status"] == STATUS_DEAD
    assert pool.select() is None
