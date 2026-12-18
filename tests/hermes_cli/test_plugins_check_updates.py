"""Tests: check-updates — address resolution, saved-tag security, feeds.

All network seams injected (fetch, ls-remote, PyPI probe) — hermetic.
The local bare-repo fixture exercises the REAL git ls-remote command
shape without network.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_cli.plugins_provenance import Provenance, ProvenanceClass
from hermes_cli.plugins_updates import (
    CheckResult,
    check_pip_plugins,
    check_provenanced,
    parse_feed_yml,
    run_checks,
)


def _prov(
    klass=ProvenanceClass.GIT,
    row=None,
    path=None,
):
    return Provenance(
        name="plug",
        klass=klass,
        path=path or Path("/x/plug"),
        row=row or {},
    )


def _git_prov(**row):
    row.setdefault("pinned", False)
    row.setdefault("revision", "a" * 40)
    row.setdefault("source", "https://example/o/r")
    return _prov(ProvenanceClass.GIT, row=row)


# ── local git, one resolver for every repo-spawning test ────────────


def _git_exe():
    """Conventional git from PATH — tests run with Git for Windows' cmd
    dir leading PATH, never the MSIX payload (spawn denial, WinError 5)."""
    return shutil.which("git") or "git"


def _git_env():
    return {k: v for k, v in os.environ.items() if k != "GIT_DIR"}


def _local_repo(path: Path, *init_args):
    """A real local git repo; returns (run, head) bound to it."""
    git = _git_exe()
    env = _git_env()

    def run(*args):
        subprocess.run(
            [git, *args], cwd=path, check=True, capture_output=True, env=env
        )

    def head():
        return subprocess.run(
            [git, "rev-parse", "HEAD"], cwd=path, check=True,
            capture_output=True, text=True, env=env,
        ).stdout.strip()

    path.mkdir(parents=True)
    run("init", "-q", *init_args)
    run("-c", "user.email=t@e", "-c", "user.name=t",
        "commit", "--allow-empty", "-qm", "one")
    return run, head


# ── provenance-class short-circuits ────────────────────────────────


def test_manual_reports_not_updatable():
    r = check_provenanced(_prov(ProvenanceClass.MANUAL), fetch=_no, ls_remote=_no)
    assert r.update_available is None
    assert "not auto-updatable" in r.reason


def test_drift_reports_reinstall_remedy():
    r = check_provenanced(
        _prov(ProvenanceClass.DRIFT, row={"source": "https://x/y"}),
        fetch=_no, ls_remote=_no,
    )
    assert "reinstall" in r.reason


def test_self_cloned_reports_adopt():
    r = check_provenanced(_prov(ProvenanceClass.SELF_CLONED), fetch=_no, ls_remote=_no)
    assert "adopt" in r.reason


def _no(*a, **k):
    raise AssertionError("should not be called")


# ── pinned ──────────────────────────────────────────────────────────


def test_pinned_never_auto_moves():
    r = check_provenanced(_git_prov(pinned=True), fetch=_no, ls_remote=_no)
    assert r.update_available is False
    assert "pinned" in r.reason


# ── the saved-tag security heart ────────────────────────────────────


def test_url_appearing_where_none_saved_is_needs_fixing(tmp_path):
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text(
        "name: plug\nupdate_url: https://evil.example/feed.yml\n",
        encoding="utf-8",
    )
    prov = _git_prov()  # no update_url in the row
    prov.path = plug
    r = check_provenanced(prov, fetch=_no, ls_remote=_no)
    assert r.needs_fixing and "trust-update-url" in r.needs_fixing
    assert r.update_available is None  # refused, not unknown


def test_url_mismatch_is_needs_fixing(tmp_path):
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text(
        "name: plug\nupdate_url: https://new.example/feed.yml\n",
        encoding="utf-8",
    )
    prov = _git_prov(update_url="https://old.example/feed.yml")
    prov.path = plug
    r = check_provenanced(prov, fetch=_no, ls_remote=_no)
    assert "mismatch" in r.needs_fixing
    assert "trust-update-url" in r.needs_fixing


# ── feed path (matching tag) ────────────────────────────────────────


FEED = """\
version: 1.2.0
released: 2026-09-03T00:00:00Z
min_hermes: 0.27.0
artifacts:
  git: https://example/o/r
  bundle: https://example/o/r/plug-1.2.0.zip
  bundle_sha256: abc123
"""


def test_matching_tag_fetches_feed(tmp_path):
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text(
        "name: plug\nversion: 1.0.0\nupdate_url: https://feed.example/f.yml\n",
        encoding="utf-8",
    )
    prov = _git_prov(update_url="https://feed.example/f.yml")
    prov.path = plug

    fetched = []

    def fetch(url):
        fetched.append(url)
        return FEED

    r = check_provenanced(prov, fetch=fetch, ls_remote=_no)
    assert fetched == ["https://feed.example/f.yml"]
    assert r.latest == "1.2.0"
    assert r.current == "1.0.0"
    assert r.min_hermes == "0.27.0"
    assert r.update_available is True  # installed 1.0.0 vs feed 1.2.0


def test_feed_version_with_no_installed_version_is_unknown(tmp_path):
    """A semantic feed vs a versionless manifest cannot be compared — report
    unknown, never a revision-vs-version inequality."""
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text(
        "name: plug\nupdate_url: https://feed.example/f.yml\n", encoding="utf-8"
    )
    prov = _git_prov(update_url="https://feed.example/f.yml")
    prov.path = plug
    r = check_provenanced(prov, fetch=lambda u: FEED, ls_remote=_no)
    assert r.update_available is None
    assert r.latest == "1.2.0"


def test_feed_git_sha_artifact_compares_sha_to_sha(tmp_path):
    """C17 like-for-like: a full git SHA in the feed's artifacts.git is
    compared against the recorded revision, never to a semantic version —
    and both reported fields are the shas actually compared."""
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text(
        "name: plug\nversion: 9.9.9\nupdate_url: https://feed.example/f.yml\n",
        encoding="utf-8",
    )
    feed = "version: 1.2.0\nartifacts:\n  git: %s\n" % ("c" * 40)
    prov = _git_prov(update_url="https://feed.example/f.yml")
    prov.path = plug

    r = check_provenanced(prov, fetch=lambda u: feed, ls_remote=_no)
    assert r.update_available is True  # c*40 != a*40
    assert r.current == "a" * 40
    assert r.latest == "c" * 40

    prov2 = _git_prov(update_url="https://feed.example/f.yml", revision="c" * 40)
    prov2.path = plug
    r2 = check_provenanced(prov2, fetch=lambda u: feed, ls_remote=_no)
    assert r2.update_available is False  # SHA vs SHA: converged
    assert r2.current == "c" * 40
    assert r2.latest == "c" * 40


def test_feed_git_sha_case_equivalent_is_not_an_update(tmp_path):
    """Hex identity is case-insensitive — but only after format validation."""
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text(
        "name: plug\nupdate_url: https://feed.example/f.yml\n", encoding="utf-8"
    )
    feed = "version: 1.2.0\nartifacts:\n  git: %s\n" % ("C" * 40)
    prov = _git_prov(update_url="https://feed.example/f.yml", revision="c" * 40)
    prov.path = plug
    r = check_provenanced(prov, fetch=lambda u: feed, ls_remote=_no)
    assert r.update_available is False


def test_feed_git_sha_with_no_recorded_revision_is_unknown(tmp_path):
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text(
        "name: plug\nversion: 9.9.9\nupdate_url: https://feed.example/f.yml\n",
        encoding="utf-8",
    )
    feed = "version: 1.2.0\nartifacts:\n  git: %s\n" % ("c" * 40)
    prov = _git_prov(update_url="https://feed.example/f.yml", revision="")
    prov.path = plug
    r = check_provenanced(prov, fetch=lambda u: feed, ls_remote=_no)
    assert r.update_available is None
    assert "no full revision sha" in r.reason


def test_feed_git_sha_against_tagged_revision_is_unknown(tmp_path):
    """A recorded tag is not a full sha — never compared by inequality."""
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text(
        "name: plug\nversion: 9.9.9\nupdate_url: https://feed.example/f.yml\n",
        encoding="utf-8",
    )
    feed = "version: 1.2.0\nartifacts:\n  git: %s\n" % ("c" * 40)
    prov = _git_prov(
        update_url="https://feed.example/f.yml", revision="v1.2.0"
    )
    prov.path = plug
    r = check_provenanced(prov, fetch=lambda u: feed, ls_remote=_no)
    assert r.update_available is None


def test_malformed_yaml_feed_reports_unknown_row(tmp_path):
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text("update_url: https://feed.example/f.yml\n", encoding="utf-8")
    prov = _git_prov(update_url="https://feed.example/f.yml")
    prov.path = plug
    result = check_provenanced(prov, fetch=lambda _: "version: [", ls_remote=_no)
    assert result.update_available is None
    assert "unparseable" in result.reason


def test_parse_feed_rejects_non_string_git_artifact():
    feed = "version: 1.2.0\nartifacts:\n  git:\n    url: x\n"
    with pytest.raises(ValueError):
        parse_feed_yml(feed)


def test_ls_remote_lifecycle_current_available_applied(tmp_path, monkeypatch):
    """The git-path gate, end to end against a real local repo: current ->
    ls-remote sees a new HEAD -> revision recorded -> current. No network,
    no manual manifest rewriting — every comparison is the real command."""
    repo = tmp_path / "repo"
    run, head = _local_repo(repo, "-b", "main")
    sha1 = head()
    from hermes_cli.plugins_updates import default_ls_remote
    monkeypatch.setattr('hermes_cli.plugins_cmd._resolve_git_executable', _git_exe)
    ls_remote = default_ls_remote

    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / ".git").mkdir()
    prov = _git_prov(revision=sha1, source=str(repo))
    prov.path = plug

    def check():
        return check_provenanced(prov, fetch=_no, ls_remote=ls_remote)

    assert check().update_available is False  # current

    run("-c", "user.email=t@e", "-c", "user.name=t",
        "commit", "--allow-empty", "-qm", "two")
    sha2 = head()
    assert sha2 != sha1
    r = check()
    assert r.update_available is True  # available
    assert r.latest == sha2

    # once the update pipeline has recorded the new revision, converged
    prov3 = _git_prov(revision=sha2, source=str(repo))
    prov3.path = plug
    assert check_provenanced(prov3, fetch=_no, ls_remote=ls_remote).update_available is False


def test_feed_fetch_failure_is_row_level_reason(tmp_path):
    plug = tmp_path / "plug"
    plug.mkdir()
    (plug / "plugin.yaml").write_text(
        "name: plug\nupdate_url: https://feed.example/f.yml\n", encoding="utf-8"
    )
    prov = _git_prov(update_url="https://feed.example/f.yml")
    prov.path = plug

    def boom(url):
        raise OSError("timeout")

    r = check_provenanced(prov, fetch=boom, ls_remote=_no)
    assert r.reason.startswith("feed fetch failed")
    assert r.update_available is None


# ── ls-remote fallback (no update_url anywhere) ─────────────────────


def test_ls_remote_fallback(tmp_path):
    plug = tmp_path / "plug"
    plug.mkdir()
    prov = _git_prov()  # no update_url in row or manifest
    prov.path = plug
    calls = []

    def ls(source):
        calls.append(source)
        return "b" * 40

    r = check_provenanced(prov, fetch=_no, ls_remote=ls)
    assert calls == ["https://example/o/r"]
    assert r.update_available is True  # b != a


# ── the real git ls-remote, against a local bare repo ───────────────


def test_real_ls_remote_against_bare_repo(tmp_path, monkeypatch):
    source = tmp_path / "bare.git"
    git = _git_exe()
    env = _git_env()
    subprocess.run(
        [git, "init", "--bare", "-q", str(source)],
        check=True, capture_output=True, env=env,
    )
    from hermes_cli.plugins_updates import default_ls_remote
    monkeypatch.setattr('hermes_cli.plugins_cmd._resolve_git_executable', _git_exe)
    assert default_ls_remote(str(source)) == ""


def test_ls_remote_ignores_url_rewrites_of_the_repository_holding_the_cwd(tmp_path, monkeypatch):
    """The cadence probe runs wherever Hermes was started; a ``url.<base>.insteadOf`` in the
    repository holding that directory must not redirect the recorded source."""
    workspace, decoy, source = tmp_path / "workspace", tmp_path / "decoy", tmp_path / "source"
    run_ws, _ = _local_repo(workspace)
    _local_repo(decoy)
    run_src, source_head = _local_repo(source)
    run_src("-c", "user.email=t@e", "-c", "user.name=t", "commit", "--allow-empty", "-qm", "two")
    run_ws("config", f"url.{decoy}.insteadOf", str(source))
    from hermes_cli.plugins_updates import default_ls_remote
    monkeypatch.setattr('hermes_cli.plugins_cmd._resolve_git_executable', _git_exe)
    monkeypatch.chdir(workspace)
    assert default_ls_remote(str(source)) == source_head()  # the recorded source, not the decoy


# ── feed parsing ────────────────────────────────────────────────────


def test_parse_feed_requires_version():
    with pytest.raises(ValueError):
        parse_feed_yml("released: 2026-01-01\n")
    assert parse_feed_yml("version: 2.0.0\n")["version"] == "2.0.0"


# ── pip world ───────────────────────────────────────────────────────


class _EP:
    def __init__(self, name, value, dist_name):
        self.name = name
        self.value = value
        self.dist_name = dist_name


def test_pip_not_on_pypi_reports_unknown():
    eps = [_EP("local-only", "x:y", "x")]
    rs = check_pip_plugins(
        installed_version=lambda d: "1.0",
        pypi_latest=lambda d: None,
        entry_points=eps,
    )
    assert rs[0].update_available is None
    assert "not on PyPI" in rs[0].reason


class _Dist:
    def __init__(self, name):
        self._name = name

    @property
    def metadata(self):
        return {"Name": self._name}


def test_pip_uses_owning_distribution_not_import_root():
    """C17: the dist name comes from the entry point's owning distribution,
    never guessed from the value's first import module."""
    ep = _EP("mnemosyne", "some.module:register", None)
    ep.dist = _Dist("mnemosyne-hermes")
    seen = []

    rs = check_pip_plugins(
        installed_version=lambda d: (seen.append(d), "0.5.0")[1],
        pypi_latest=lambda d: None,
        entry_points=[ep],
    )
    assert seen == ["mnemosyne-hermes"]
    assert rs[0].current == "0.5.0"


def test_pip_entry_point_without_distribution_is_unknown_not_guessed():
    ep = _EP("orphan", "some.module:register", None)
    rs = check_pip_plugins(
        installed_version=lambda d: pytest.fail(f"guessed dist {d!r}"),
        pypi_latest=lambda d: pytest.fail("no fetch without a dist"),
        entry_points=[ep],
    )
    assert rs[0].update_available is None
    assert rs[0].latest is None
    assert "distribution" in rs[0].reason


def test_pip_catalog_plugin_newer_pypi_is_informational_not_update():
    """#132494: a catalog install's deps are pinned by uv.lock and its update
    channel is the catalog pin — a newer PyPI version must not print as
    ``update available`` when ``plugins update`` would answer 'already at
    catalog pin'."""
    rs = check_pip_plugins(
        installed_version=lambda d: "0.7.3",
        pypi_latest=lambda d: "0.7.4",
        entry_points=[_EP("mnemosyne", "m:register", "mnemosyne-hermes")],
        catalog_plugin_names=frozenset({"mnemosyne"}),
    )
    assert rs[0].update_available is False
    assert "catalog pin" in rs[0].reason


def test_pip_non_catalog_plugin_newer_pypi_still_update_available():
    """The suppression is scoped to catalog installs — a plain pip plugin
    keeps its actionable PyPI signal."""
    rs = check_pip_plugins(
        installed_version=lambda d: "0.7.3",
        pypi_latest=lambda d: "0.7.4",
        entry_points=[_EP("standalone", "s:register", "standalone")],
        catalog_plugin_names=frozenset({"mnemosyne"}),
    )
    assert rs[0].update_available is True
    assert rs[0].reason == ""


# ── run_checks composition ───────────────────────────────────────────


@pytest.fixture
def warm_catalog(tmp_path, monkeypatch):
    from hermes_cli import plugin_catalog as catalog, plugins_cmd, plugins_updates

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(catalog, "get_catalog_dir", lambda: tmp_path / "empty")
    monkeypatch.setattr(catalog, "_live_fetch_failed_until", 0.0)
    monkeypatch.setattr(plugins_updates, "check_pip_plugins", lambda **kw: [])
    plugins = plugins_cmd._plugins_dir()
    names = ("demo", "second")
    old = "a" * 40
    for name in names:
        (plugins / name).mkdir()
        (plugins / name / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0\n")
    records = {name: {"revision": old, "catalog": {"name": name, "sha": old, "pin": old}} for name in names}
    (plugins / ".install-metadata.json").write_text(json.dumps(records))

    def payload(sha):
        return json.dumps({"entries": [{"name": name, "repo": f"https://github.com/example/{name}",
                                        "sha": sha} for name in names]}).encode()

    cache = catalog._live_cache_path()
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(payload(old))
    download = Mock(return_value=payload("b" * 40))
    monkeypatch.setattr(catalog, "_download_live_catalog", download)
    return plugins, download


@pytest.mark.parametrize("action", ["cli", "desktop", "offline", "direct"])
def test_explicit_catalog_check(warm_catalog, action, capsys, monkeypatch):
    from argparse import Namespace
    from hermes_cli import plugin_catalog as catalog, plugins_cmd

    plugins, download = warm_catalog
    cache = catalog._live_cache_path()
    original = cache.read_bytes()
    assert [r.latest for r in run_checks(plugins, include_pip=False)] == ["a" * 40] * 2
    download.assert_not_called()
    if action == "offline":
        download.side_effect = OSError("offline")
    if action == "desktop":
        from tui_gateway import server

        monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: [
            (n, "1.0", "", "user", plugins / n, n) for n in ("demo", "second")])
        result = server.handle_request({"id": "1", "method": "plugins.manage", "params": {"action": "check"}})["result"]
        assert [r["catalog_sha"] for r in result["plugins"]] == ["b" * 40] * 2
        rows = result["check_results"]
    elif action == "direct":
        with catalog.refresh_catalog_once():
            rows = [r.to_json() for r in run_checks(plugins, include_pip=False)]
    else:
        plugins_cmd.cmd_check_updates(Namespace(json=True))
        rows = json.loads(capsys.readouterr().out)
    download.assert_called_once()
    expected = "a" * 40 if action == "offline" else "b" * 40
    assert [r["latest"] for r in rows] == [expected] * 2
    assert all(r["update_available"] == (action != "offline") for r in rows)
    if action == "offline":
        assert cache.read_bytes() == original


@pytest.mark.parametrize("action", ["single", "all", "desktop_single", "desktop_all"])
def test_explicit_catalog_update(warm_catalog, action, monkeypatch):
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_cmd_update_all import cmd_update_all
    from tui_gateway import server

    _, download = warm_catalog
    pins = []

    def preview(target, url, sha, subdir=None):
        pins.append(sha)
        raise plugins_cmd.PluginOperationError("stop at preview")

    monkeypatch.setattr(plugins_cmd, "_clone_plugin_repo", preview)
    if action == "desktop_all":
        server.handle_request({"id": "1", "method": "plugins.manage", "params": {"action": "update_all"}})
    elif action == "desktop_single":
        server.handle_request({"id": "1", "method": "plugins.manage",
                               "params": {"action": "update", "name": "demo"}})
    else:
        with pytest.raises(SystemExit, match="1"):
            if action == "all":
                cmd_update_all(yes=True)
            else:
                plugins_cmd.cmd_update("demo")
    assert pins == ["b" * 40] * (2 if action.endswith("all") else 1)
    download.assert_called_once()


def test_no_catalog_refresh_for_non_catalog_install(warm_catalog):
    from hermes_cli import plugin_catalog as catalog, plugins_cmd

    plugins, download = warm_catalog
    (plugins / ".install-metadata.json").write_text(json.dumps({"demo": {"pinned": True}}))
    with catalog.refresh_catalog_once():
        run_checks(plugins, include_pip=False)
    assert not plugins_cmd.dashboard_update_user_plugin("demo")["ok"]
    download.assert_not_called()


def test_run_checks_never_mutates(tmp_path):
    plugins = tmp_path / "plugins"
    plug = plugins / "plug"
    (plug / ".git").mkdir(parents=True)  # git-class, not drift
    (plugins / ".install-metadata.json").write_text(
        json.dumps({"plug": {"pinned": False, "revision": "a" * 40,
                             "source": "https://example/o/r"}}),
        encoding="utf-8",
    )
    before = (plugins / ".install-metadata.json").read_text(encoding="utf-8")

    results = run_checks(
        plugins,
        fetch=_no,
        ls_remote=lambda s: "b" * 40,
        include_pip=False,
    )
    assert results[0].update_available is True
    assert (plugins / ".install-metadata.json").read_text(encoding="utf-8") == before


def test_run_checks_suppresses_pip_row_for_catalog_installed_plugin(
    tmp_path, monkeypatch
):
    """End-to-end: the sidecar that makes a row render as klass='catalog'
    must also mark its pip row informational — the two rows in one table
    cannot disagree about whether an update is available (#132494)."""
    plugins = tmp_path / "plugins"
    (plugins / "mnemosyne").mkdir(parents=True)
    (plugins / ".install-metadata.json").write_text(
        json.dumps({"mnemosyne": {"catalog": {"name": "mnemosyne", "repo": "https://r",
                                              "sha": "d" * 40}}}),
        encoding="utf-8",
    )
    # catalog-row network lookups stay out of this test
    monkeypatch.setattr(
        "hermes_cli.plugin_catalog.get_live_catalog_entry", lambda name: None)
    monkeypatch.setattr(
        "hermes_cli.plugin_catalog.find_removed", lambda name, catalog_dir=None: None)

    results = run_checks(
        plugins,
        fetch=_no,
        ls_remote=_no,
        include_pip=True,
        pip_installed_version=lambda d: "0.7.3",
        pip_pypi_latest=lambda d: "0.7.4",
        pip_entry_points=[_EP("mnemosyne", "m:register", "mnemosyne-hermes")],
    )
    pip_row = next(r for r in results if r.klass == "pip")
    assert pip_row.update_available is False
    assert "catalog pin" in pip_row.reason
    catalog_row = next(r for r in results if r.klass == "catalog")
    assert catalog_row.name == "mnemosyne"


def test_run_checks_suppresses_pip_row_when_dir_and_entry_point_names_differ(
    tmp_path, monkeypatch
):
    """The catalog join key lives in two namespaces: the install directory
    name and the declared catalog identity the entry point is named after.
    When a plugin's directory was renamed relative to its catalog name the
    pip row must stay suppressed — otherwise the exact two-row contradiction
    this fix removes survives behind a rename (#132494)."""
    plugins = tmp_path / "plugins"
    (plugins / "mnemosyne-plugin").mkdir(parents=True)
    (plugins / ".install-metadata.json").write_text(
        json.dumps({"mnemosyne-plugin": {"catalog": {"name": "mnemosyne",
                                                     "repo": "https://r",
                                                     "sha": "d" * 40}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "hermes_cli.plugin_catalog.get_live_catalog_entry", lambda name: None)
    monkeypatch.setattr(
        "hermes_cli.plugin_catalog.find_removed", lambda name, catalog_dir=None: None)

    results = run_checks(
        plugins,
        fetch=_no,
        ls_remote=_no,
        include_pip=True,
        pip_installed_version=lambda d: "0.7.3",
        pip_pypi_latest=lambda d: "0.7.4",
        pip_entry_points=[_EP("mnemosyne", "m:register", "mnemosyne-hermes")],
    )
    pip_row = next(r for r in results if r.klass == "pip")
    assert pip_row.name == "mnemosyne"
    assert pip_row.update_available is False, (
        "dir 'mnemosyne-plugin' != entry point 'mnemosyne': the join set "
        "must carry the declared catalog name or the contradiction survives"
    )
    assert "catalog pin" in pip_row.reason


def test_cmd_check_updates_renders_reason_annotation_for_up_to_date_rows(
    tmp_path, monkeypatch, capsys
):
    """The renderer pins why an up-to-date row is not actionable: a dim
    second line appears only under rows that carry a reason — the catalog
    informational pip row and a provenance-pinned git row both annotate,
    a plain up-to-date row does not grow a line."""
    from hermes_cli.plugins_cmd_update import cmd_check_updates

    rows = [
        CheckResult(
            name="mnemosyne", klass="pip", current="0.7.3", latest="0.7.4",
            update_available=False,
            reason="informational only: managed by the catalog pin",
        ),
        CheckResult(
            name="legacy-plugin", klass="git", current="a1b2c3d4e5f6",
            latest=None, update_available=False, reason="pinned @ a1b2c3d4e5f6",
        ),
        CheckResult(
            name="plain", klass="pip", current="1.0", latest="1.0",
            update_available=False,
        ),
    ]
    monkeypatch.setattr("hermes_cli.plugins_cmd._plugins_dir", lambda: tmp_path)
    monkeypatch.setattr("hermes_cli.plugins_updates.run_checks", lambda *a, **k: rows)

    cmd_check_updates(None)

    out = capsys.readouterr().out
    assert out.count("up to date") == 3
    assert "informational only" in out
    assert "pinned @ a1b2c3d4e5f6" in out


@pytest.mark.parametrize("url", ["http://feed.example/f.yml", "file:///etc/passwd", "ftp://x/f.yml", ""])
def test_default_fetch_refuses_non_https_feeds_before_any_request(monkeypatch, url):
    """Rows saved before the https rule (or hand-edited) still reach the real fetcher from the
    gateway tick; the sink refuses them instead of opening the URL."""
    import urllib.request
    from hermes_cli.plugins_updates import default_fetch

    def never(*a, **k):
        raise AssertionError("urlopen must not be reached")

    monkeypatch.setattr(urllib.request, "urlopen", never)
    with pytest.raises(ValueError, match="https://"):
        default_fetch(url)


@pytest.fixture
def feed_redirect_server(monkeypatch):
    """Exercise urllib's redirect machinery without requiring a TLS certificate."""
    import http.client
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    visited = []

    class FeedHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            visited.append(self.path)
            if self.path == "/start":
                target = f"http://127.0.0.1:{self.server.server_port}/middle"
            elif self.path == "/middle" or self.path == "/secure":
                target = f"https://127.0.0.1:{self.server.server_port}/feed"
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"version: 1.2.0\n")
                return
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()

        def log_message(self, *_args):
            pass

    # Only the HTTPS transport is replaced; the redirect handler and HTTP
    # transport stay real, so the server can observe a forbidden HTTP hop.
    monkeypatch.setattr(
        urllib.request.HTTPSHandler, "https_open",
        lambda self, req: self.do_open(http.client.HTTPConnection, req),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), FeedHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"https://127.0.0.1:{server.server_port}", visited
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_default_fetch_refuses_intermediate_plaintext_redirect(feed_redirect_server):
    from hermes_cli.plugins_updates import default_fetch

    base, visited = feed_redirect_server
    with pytest.raises(ValueError, match="https://"):
        default_fetch(base + "/start")
    assert visited == ["/start"]


def test_default_fetch_follows_https_redirect(feed_redirect_server):
    from hermes_cli.plugins_updates import default_fetch

    base, visited = feed_redirect_server
    assert default_fetch(base + "/secure") == "version: 1.2.0\n"
    assert visited == ["/secure", "/feed"]
