"""The catalog name census (evals/plugin_identity/census_catalog.py) reports what the fetched files say.

Fed with bytes, rows and git repositories in a temporary folder: nothing comes from the network.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals.plugin_identity import census_catalog
from evals.plugin_identity.census_catalog import (
    CensusError, PinnedRepo, catalog_files, census_row, package_name, read_desktop_part, read_entry_points,
    read_manifest, summary,
)

DEEP = 200_000   # more nested lists than any supported Python decodes


@pytest.mark.parametrize(("file", "content", "name", "name_type"), [
    ("plugin.yaml", b"name: hello", "hello", "str"),
    ("plugin.json", b'\xef\xbb\xbf{"name": "hello"}', "hello", "str"),
    ("plugin.yaml", b"name: on", True, "bool"),
    ("plugin.yaml", b"name: 001", 1, "int"),
    ("plugin.yaml", b"name:", None, "NoneType"),
    ("plugin.json", b'{"name": "hello"}', "hello", "str"),
])
def test_a_manifest_name_keeps_the_type_it_parses_as(file, content, name, name_type):
    found = read_manifest(file, content)
    assert found == {"name": name, "name_type": name_type}
    assert type(found["name"]) is type(name)


@pytest.mark.parametrize(("file", "content"), [
    ("plugin.yaml", b"version: 1"), ("plugin.yaml", b"- name"), ("plugin.yaml", b"name: ["),
    ("plugin.yaml", b"name: \xe9"), ("plugin.json", b"name: hello"),
    ("plugin.json", b'{"name": "\\ud800"}'),
    ("plugin.yaml", b'name: "\\ud800"'),
])
def test_a_manifest_without_a_readable_name_is_an_error(file, content):
    assert set(read_manifest(file, content)) == {"error"}


def test_only_hermes_entry_points_are_read():
    project = b"""
[project.entry-points."hermes_agent.plugins"]
hello = "hello_plugin"
[project.entry-points."other_app.plugins"]
elsewhere = "hello_plugin.other"
"""
    assert read_entry_points(project) == [{"group": "hermes_agent.plugins", "name": "hello", "target": "hello_plugin"}]
    assert read_entry_points(b"[project]\nname = 'hello'") == []


def test_the_root_desktop_file_wins_as_it_does_in_the_app():
    nested = {"desktop/plugin.js": b"export default { id: 'nested' }"}
    both = {**nested, "plugin.js": b"export default { id: 'root' }"}
    assert read_desktop_part({"plugin.yaml": b"name: x"}) is None
    assert (read_desktop_part(nested)["entry"], read_desktop_part(nested)["id"]) == ("desktop/plugin.js", "nested")
    assert (read_desktop_part(both)["entry"], read_desktop_part(both)["id"]) == ("plugin.js", "root")
    unread = read_desktop_part({"plugin.js": b"export default make()"})
    assert (unread["id"], unread["unresolved"]) == (None, "computed")


def _row(name, manifests, desktop=None, **fields):
    found = {file: {"name": value, "name_type": type(value).__name__} for file, value in manifests.items()}
    return {"file_stem": name, "name": name, "failure": None, "repo": f"https://github.com/someone/{name}",
            "manifest_file": next(iter(found), None), "manifests": found, "entry_points": [], "errors": [],
            "desktop": desktop and read_desktop_part({"desktop/plugin.js": desktop}), **fields}


def test_a_dashboard_manifest_does_not_name_the_package():
    assert package_name(_row("a", {"plugin.yaml": "b", "dashboard/manifest.json": "c"})) == "b"
    assert package_name(_row("a", {"dashboard/manifest.json": "c"})) is None
    assert package_name(_row("a", {})) is None


def _sections(text):
    """Each heading, without its count, with the first cell of every row in its table."""
    tables = {}
    for part in text.split("\n## ")[1:]:
        heading, _, body = part.partition("\n")
        rows = [line.split(" | ")[0].removeprefix("| ") for line in body.splitlines() if line.startswith("| ")][1:]
        title, _, count = heading.rpartition(": ")
        assert not title or int(count) == len(rows)
        tables[title or heading] = rows
    return tables


def test_the_summary_lists_each_entry_under_what_is_different_about_it():
    text = summary([
        _row("same", {"plugin.yaml": "same"}, b"export default { id: 'same' }"),
        _row("other-id", {"plugin.yaml": "other-id"}, b"export default { id: 'old' }"),
        _row("no-id", {"plugin.yaml": "no-id"}, b"export default make()"),
        _row("renamed", {"plugin.yaml": "same"}),
        _row("number", {"plugin.yaml": 7}),
        _row("moved", {"plugin.json": "moved"}, file_stem="old-file"),
        _row("capital", {"plugin.json": "capital"}, b"export default { id: 'Capital' }"),
        _row("halves", {"plugin.yaml": "halves", "dashboard/manifest.json": "tab"}),
        _row("pip", {"plugin.yaml": "pip"}, entry_points=[
            {"group": "hermes_agent.plugins", "name": point, "target": "x", "declared_in": "plugin"}
            for point in ("pip", "pip-old")]),
        _row("bare", {}, b"export default { id: 'bare' }"),
        _row("ours", {"plugin.yaml": "ours"}, b"export default { id: 'our' }",
             repo="https://github.com/NousResearch/ours"),
        {"file_stem": "gone", "name": "gone", "repo": "https://github.com/someone/gone",
         "failure": {"kind": "repo_unavailable", "detail": "no answer"}},
    ])
    assert "- catalog entries: 12\n- read: 11\n- failed: 1\n" in text
    assert "- entries with a Desktop part: 6\n- Desktop id equal to the manifest name: 1\n" in text
    found = _sections(text)
    assert found["Desktop id different from the manifest name"] == ["other-id", "capital", "ours"]
    assert "| ours | ours | our | https://github.com/NousResearch/ours | Nous |" in text
    assert "| other-id | other-id | old | https://github.com/someone/other-id |  |" in text
    assert found["Desktop id without a package manifest name"] == ["bare"]
    assert found["Desktop id unresolved"] == ["no-id"]
    assert found["Catalog name different from the manifest name"] == ["renamed", "number"]
    assert found["File stem different from the catalog name"] == ["old-file"]
    assert found["Names outside `^[a-z0-9_-]{1,64}$`"] == ["capital"]
    assert found["Names that do not parse as text"] == ["number"]
    assert found["Manifest names used by more than one entry"] == ["same"]
    assert found["Manifest name different from another manifest in the same package"] == ["halves"]
    assert found["Entry-point names different from the manifest name"] == ["pip"]
    assert "| pip | pip | pip-old | hermes_agent.plugins | plugin |" in text
    assert found["Entries that could not be read"] == ["gone"]


# The whole run

ENTRY_POINT = b"[project.entry-points.'hermes_agent.plugins']\nhello = 'hello_plugin'\n"


def _entry(name, repo=None, sha="0" * 40, subdir=""):
    return f"name: {name}\nrepo: {repo or f'https://example.invalid/{name}'}\nsha: '{sha}'\nsubdir: '{subdir}'\n"


@pytest.fixture
def run_census(tmp_path, monkeypatch):
    """Runs the script over a catalog of *plugins* (name to files) and returns the path of its report."""
    def run(plugins):
        catalog = tmp_path / "catalog"
        catalog.mkdir()
        for name in plugins:
            (catalog / f"{name}.yaml").write_text(_entry(name), encoding="utf-8")
        monkeypatch.setattr(census_catalog, "get_catalog_dir", lambda: catalog)
        monkeypatch.setattr(PinnedRepo, "read", lambda self, sha, folder, names: plugins[self._url.rsplit("/", 1)[1]])
        monkeypatch.setattr(sys, "argv", ["census_catalog.py", "--out", str(tmp_path)])
        census_catalog.main()
    return run


@pytest.mark.parametrize("files", [
    {"plugin.json": b"[" * DEEP + b"]" * DEEP},
    {"plugin.json": b'{"name": "\\ud800"}'},
    {"plugin.yaml": b"name: bad", "pyproject.toml": b"a = " + b"[" * DEEP + b"]" * DEEP},
], ids=["nested too deeply", "name that is not text", "project file nested too deeply"])
def test_a_malformed_file_is_an_error_of_its_own_entry(files, run_census, tmp_path):
    run_census({"bad": files, "good": {"plugin.yaml": b"name: good"}})
    rows = {row["name"]: row for row in json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))}
    assert rows["bad"]["errors"]
    assert (package_name(rows["good"]), rows["good"]["errors"]) == ("good", [])


@pytest.mark.parametrize(("manifest", "count"), [
    ({}, 0), ({"dashboard/manifest.json": b'{"name": "tab"}'}, 0), ({"plugin.yaml": b"version: 1"}, 0),
    ({"plugin.yaml": b"name: hello"}, 0), ({"plugin.yaml": b"name: other"}, 1),
], ids=["no manifest", "only a dashboard manifest", "manifest without a name", "same name", "another name"])
def test_an_entry_point_is_compared_only_with_a_manifest_name(manifest, count, run_census, tmp_path, capsys):
    run_census({"hello": {**manifest, "pyproject.toml": ENTRY_POINT}})
    assert f"## Entry-point names different from the manifest name: {count}\n" in capsys.readouterr().out
    [row] = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert [point["name"] for point in row["entry_points"]] == ["hello"]


@pytest.mark.platforms("posix")
def test_a_report_that_cannot_be_written_leaves_the_previous_one(run_census, tmp_path):
    import resource
    report = tmp_path / "results.json"
    report.write_text("[{}]", encoding="utf-8")
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1000, limits[1]))   # like a disk that fills up
    try:
        with pytest.raises(OSError):
            run_census({f"plugin-{n}": {"plugin.yaml": b"name: x"} for n in range(5)})
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    assert report.read_text(encoding="utf-8") == "[{}]"


@pytest.mark.parametrize("content", [b"name: caf\xe9\n", b"[" * DEEP + b"]" * DEEP, b'name: "\\ud800"', None],
                         ids=["not UTF-8", "nested too deeply", "name that is not text", "a folder"])
def test_a_catalog_file_that_cannot_be_read_is_an_invalid_entry(content, tmp_path):
    if content is None:
        (tmp_path / "bad.yaml").mkdir()
    else:
        (tmp_path / "bad.yaml").write_bytes(content)
    (tmp_path / "good.yaml").write_text(_entry("good"), encoding="utf-8")
    bad, good = catalog_files(tmp_path)
    assert (bad.stem, bad.name, bad.entry, good.entry.name) == ("bad", None, None, "good")
    assert census_row(bad, {})["failure"]["kind"] == "invalid_entry"


# Fetching

BUSY = 120
BUSY_TEXT = "remote: You have exceeded a secondary rate limit."
REFUSED = "fatal: unable to access 'https://example.invalid/x/': The requested URL returned error: 403"


def _fetch(monkeypatch, answers):
    """The waits of a fetch that gets *answers* (error texts) in turn and then succeeds, and how it failed."""
    left, waits = list(answers), []

    def git(self, *args, **options):
        if args[0] == "fetch" and left:
            raise CensusError("git_failed", left.pop(0))
        return b"a public repository answers"
    monkeypatch.setattr(PinnedRepo, "_git", git)
    monkeypatch.setattr(census_catalog.time, "sleep", waits.append)
    try:
        PinnedRepo("https://example.invalid/x", Path("unused"))._fetch("0" * 40)
    except CensusError as exc:
        return waits, exc.kind
    return waits, None


@pytest.mark.parametrize(("answer", "wait"), [
    (f"{BUSY_TEXT}\n{REFUSED}", BUSY),
    (f"remote: API Rate Limit Exceeded\n{REFUSED}", BUSY),
    (f"remote: Too Many Requests\n{REFUSED}", BUSY),
    ("fatal: unable to access 'https://example.invalid/x/': The requested URL returned error: 429", BUSY),
    ("remote: API rate limit exceeded\nfatal: repository 'https://example.invalid/x/' not found", BUSY),
    (REFUSED, 5),
    ("fatal: unable to access 'https://example.invalid/x/': Could not resolve proxy: proxy host not found", 5),
], ids=["rate limit", "rate limit in capitals", "too many requests", "429", "rate limit as 404", "403", "proxy"])
def test_a_temporary_fetch_error_is_tried_again(answer, wait, monkeypatch):
    assert _fetch(monkeypatch, [answer]) == ([wait], None)


@pytest.mark.parametrize(("answer", "kind"), [
    ("remote: Repository not found.", "repo_unavailable"),
    ("fatal: repository 'https://example.invalid/x/' not found", "repo_unavailable"),
    ("fatal: remote error: upload-pack: not our ref 0", "commit_unavailable"),
])
def test_an_answer_about_the_repository_is_final(answer, kind, monkeypatch):
    assert _fetch(monkeypatch, [answer]) == ([], kind)


def test_only_a_refusal_that_lasts_makes_a_repository_unavailable(monkeypatch):
    assert _fetch(monkeypatch, [REFUSED] * 9)[1] == "repo_unavailable"
    assert _fetch(monkeypatch, [f"remote: rate limit\n{REFUSED}"] * 99)[1] == "fetch_failed"


@pytest.mark.platforms("posix")
def test_a_long_error_text_is_read_in_full_and_stored_in_part(tmp_path, monkeypatch):
    """A stand-in ``git`` refuses every fetch, and says why at the start of a long answer."""
    (tmp_path / "answer").write_text(f"{BUSY_TEXT}\n" + "remote: more\n" * 100 + REFUSED, encoding="utf-8")
    git = tmp_path / "git"
    git.write_text(f"#!/bin/sh\ncase \"$*\" in *' fetch '*) cat '{tmp_path}/answer' >&2; exit 128;; esac\n",
                   encoding="utf-8")
    git.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    waits = []
    monkeypatch.setattr(census_catalog, "time", SimpleNamespace(sleep=waits.append))   # ``subprocess`` keeps the real one
    (tmp_path / "x.yaml").write_text(_entry("x"), encoding="utf-8")
    [item] = catalog_files(tmp_path)
    failure = census_row(item, {item.entry.repo: PinnedRepo(item.entry.repo, tmp_path / "cache")})["failure"]
    assert (waits[0], failure["kind"]) == (BUSY, "fetch_failed")
    assert failure["detail"].endswith(REFUSED) and len(failure["detail"]) < 1000


# Git repositories

def _git(folder, *args, stdin=""):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@example.invalid", *args], cwd=folder, env=env,
                          input=stdin, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def publish(tmp_path, monkeypatch):
    """Commits *files* and symbolic *links* (path to text) to a repository; returns its URL and the commit."""
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")

    def commit(files, links=()):
        source = tmp_path / "source"
        source.mkdir()
        _git(source, "init", "-q")
        _git(source, "config", "uploadpack.allowFilter", "true")
        _git(source, "config", "uploadpack.allowAnySHA1InWant", "true")
        for mode, entries in (("100644", files), ("120000", dict(links))):
            for path, text in entries.items():
                oid = _git(source, "hash-object", "-w", "--stdin", stdin=text)
                _git(source, "update-index", "--add", "--cacheinfo", f"{mode},{oid},{path}")
        _git(source, "commit", "-q", "-m", "plugin")
        return source.as_uri(), _git(source, "rev-parse", "HEAD")
    return commit


def _stopped_before_origin(cache, url):
    _git(cache, "init", "-q", "--bare")


def _stopped_during_a_fetch(cache, url):
    _git(cache, "init", "-q", "--bare")
    _git(cache, "remote", "add", "origin", url)
    (cache / "shallow.lock").touch()


def _stopped_while_adding_origin(cache, url):
    _git(cache, "init", "-q", "--bare")
    (cache / "config.lock").touch()


@pytest.mark.parametrize("interrupted", [_stopped_before_origin, _stopped_while_adding_origin, _stopped_during_a_fetch])
def test_an_interrupted_run_can_be_continued(interrupted, publish, tmp_path, monkeypatch):
    monkeypatch.setattr(census_catalog.time, "sleep", lambda seconds: None)
    url, sha = publish({"plugin.yaml": "name: hello"})
    cache = tmp_path / "cache"
    cache.mkdir()
    interrupted(cache, url)
    assert PinnedRepo(url, cache).read(sha, "", ["plugin.yaml"]) == {"plugin.yaml": b"name: hello"}


FAR = "https://example.invalid/"


@pytest.mark.parametrize(("field", "value", "kind"), [
    ("subdir", "a\\ud800", "invalid_entry"), ("subdir", "a\\0", "invalid_entry"),
    ("repo", FAR + "a\\ud800", "invalid_entry"), ("repo", FAR + "a\\0", "invalid_entry"),
    ("repo", FAR + "a" * 300, "os_error"), ("repo", FAR + "a" * 200_000, "os_error"),
], ids=["subdir not text", "subdir with NUL", "repo not text", "repo with NUL", "repo too long for a folder",
        "repo too long for a command"])
def test_a_catalog_value_git_cannot_be_given_is_an_error_of_its_own_entry(
        field, value, kind, publish, tmp_path, monkeypatch):
    url, sha = publish({"plugin.yaml": "name: good"})
    repo = "https://example.invalid/repo"
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.{url}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", repo)
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    (catalog / "good.yaml").write_text(_entry("good", repo, sha), encoding="utf-8")
    values = {"repo": repo, "subdir": "", field: value}
    (catalog / "bad.yaml").write_text(
        f"name: bad\nsha: '{sha}'\n" + "".join(f'{key}: "{text}"\n' for key, text in values.items()), encoding="utf-8")
    monkeypatch.setattr(census_catalog, "get_catalog_dir", lambda: catalog)
    monkeypatch.setattr(sys, "argv", ["census_catalog.py", "--out", str(tmp_path)])
    census_catalog.main()
    bad, good = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert (bad["file_stem"], bad["failure"]["kind"]) == ("bad", kind)
    assert kind != "os_error" or "too long" in bad["failure"]["detail"]
    assert (package_name(good), good["failure"]) == ("good", None)


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root may write to a read-only folder")
def test_a_cache_that_cannot_be_written_stops_the_census_and_leaves_the_previous_report(tmp_path, monkeypatch):
    (tmp_path / "results.json").write_text("[{}]", encoding="utf-8")
    catalog = tmp_path / "catalog"
    catalog.mkdir()
    (catalog / "good.yaml").write_text(_entry("good"), encoding="utf-8")
    monkeypatch.setattr(census_catalog, "get_catalog_dir", lambda: catalog)
    monkeypatch.setattr(sys, "argv", ["census_catalog.py", "--out", str(tmp_path)])
    (tmp_path / "src").mkdir(mode=0o500)
    with pytest.raises(PermissionError):
        census_catalog.main()
    assert (tmp_path / "results.json").read_text(encoding="utf-8") == "[{}]"


def test_a_census_without_git_stops_and_leaves_the_previous_report(run_census, tmp_path, monkeypatch):
    (tmp_path / "results.json").write_text("[{}]", encoding="utf-8")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit):
        run_census({"good": {"plugin.yaml": b"name: good"}})
    assert (tmp_path / "results.json").read_text(encoding="utf-8") == "[{}]"


@pytest.fixture
def linked_row(publish, tmp_path):
    """The census row of the plugin in folder ``plugin`` of a repository with these files and links."""
    def row(files, links):
        url, sha = publish(files, links)
        (tmp_path / "x.yaml").write_text(_entry("x", sha=sha, subdir="plugin"), encoding="utf-8")
        [item] = catalog_files(tmp_path)
        return census_row(item, {item.entry.repo: PinnedRepo(url, tmp_path / "cache")})
    return row


DESKTOP = "export default { id: 'x' }"


@pytest.mark.parametrize(("files", "links"), [
    ({"plugin/plugin.yaml": "name: x", "plugin/desktop/plugin.js": DESKTOP}, {"plugin/docs": "../elsewhere"}),
    ({"real/place/plugin.yaml": "name: x", "real/place/desktop/plugin.js": DESKTOP}, {"plugin": "real/place"}),
], ids=["link beside the Desktop part", "plugin folder is a link"])
def test_a_plugin_is_read_through_links_the_installers_accept(files, links, linked_row):
    row = linked_row(files, links)
    assert row["failure"] is None
    assert (package_name(row), row["desktop"]["id"], row["errors"]) == ("x", "x", [])


@pytest.mark.parametrize(("files", "links", "name"), [
    ({"plugin/desktop/plugin.js": DESKTOP, "shared/plugin.json": '{"name": "x"}'},
     {"plugin/plugin.json": "../shared/plugin.json"}, "x"),
    ({"plugin/desktop/plugin.js": DESKTOP}, {"plugin/plugin.yaml": "../../outside/plugin.yaml"}, None),
    ({"plugin/plugin.yaml": "name: x", "plugin/plugin.js": DESKTOP}, {"plugin/sub/__pycache__/x": "../elsewhere"}, "x"),
], ids=["plugin.json out of its folder", "plugin.yaml out of the repository", "link under __pycache__"])
def test_a_link_the_census_treats_unlike_an_installer_is_read_as_documented(files, links, name, linked_row):
    row = linked_row(files, links)
    assert (row["failure"], row["errors"]) == (None, [])
    assert (package_name(row), row["desktop"]["id"]) == (name, "x")


@pytest.mark.parametrize(("files", "links"), [
    ({"shared/plugin.js": DESKTOP}, {"plugin/desktop": "../shared"}),
    ({"shared/plugin.js": DESKTOP}, {"plugin/desktop/plugin.js": "../../shared/plugin.js"}),
    ({"plugin/desktop/plugin.js": DESKTOP}, {"plugin/desktop/style.css": "../../style.css"}),
    ({"plugin/plugin.js": DESKTOP}, {"plugin/docs": "../elsewhere"}),
], ids=["folder", "entry", "file beside the entry", "file in a root part"])
def test_a_desktop_part_with_a_link_is_reported_as_not_installed(files, links, linked_row):
    row = linked_row({"plugin/plugin.yaml": "name: x", **files}, links)
    assert (package_name(row), row["desktop"]) == ("x", None)
    assert "symbolic link" in row["errors"][0]
