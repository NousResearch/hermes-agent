"""Hermes neither searches nor sources skills.sh or ClawHub; GitHub shorthand still works.

Everything runs through the real entry points and source adapters. Only the HTTP client is replaced,
so ``web.urls`` is every request the hub code tried to make. All skills here are invented.
"""

import io
import json
import sys
import zipfile
from argparse import Namespace

import httpx
import pytest
from rich.console import Console

import hermes_cli.skills_hub as cli_hub

REGISTRY_HOSTS = {"skills.sh", "www.skills.sh", "clawhub.ai"}
LOBEHUB = "chat-agents.lobehub.com"
GITHUB_REPOS = ("acme/skills", "github/acme-kit", "lobehub/acme-kit")
SKILLS_SH_ID, CLAWHUB_ID = "skills-sh/acme/skills/acme-notes", "clawhub/acme-notes"
CLAWHUB_ROW = {"name": "Acme Notes", "description": "Take notes.", "source": "clawhub",
               "identifier": "acme-notes", "trust_level": "community", "tags": []}
SKILLS_SH_ROW = {**CLAWHUB_ROW, "name": "acme-notes", "source": "skills.sh", "identifier": SKILLS_SH_ID,
                 "repo": "acme/skills", "path": "acme-notes", "resolved_github_id": "acme/skills/skills/acme-notes"}
GITHUB_ROW = {**SKILLS_SH_ROW, "source": "github", "identifier": "acme/skills/skills/acme-notes",
              "path": "skills/acme-notes"}


class Web:
    """The internet as the hub code sees it: an index, LobeHub, a GitHub repo and both registries."""

    def __init__(self):
        self.urls: list[httpx.URL] = []
        self.index: list[dict] | None = [{**CLAWHUB_ROW, "name": "unrelated", "identifier": "official/x/unrelated",
                                          "source": "official"}]
        self.body = "# Acme notes, version one"
        self.owner = "acme"

    @property
    def hosts(self) -> list[str]:
        return [url.host for url in self.urls]

    @property
    def registry_hosts(self) -> list[str]:
        return [host for host in self.hosts if host in REGISTRY_HOSTS]

    @property
    def skill_md(self) -> str:
        return f"---\nname: acme-notes\ndescription: Take notes.\n---\n{self.body}\n"

    def client(self, **kwargs):
        return httpx.Client(transport=httpx.MockTransport(self.handle), **kwargs)

    def handle(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        self.urls.append(request.url)
        if path.endswith("/api/skills-index.json"):
            return httpx.Response(503) if self.index is None else httpx.Response(200, json={"skills": self.index})
        if host == LOBEHUB:
            agent = {"identifier": "lobe-notes", "meta": {"title": "lobe-notes", "description": "Notes agent"}}
            return {"/index.json": httpx.Response(200, json={"agents": [agent]}),
                    "/lobe-notes.json": httpx.Response(200, json=agent)}.get(path, httpx.Response(404))
        if path == "/acme-notes/SKILL.md":  # a skill at a plain web address, on any site
            return httpx.Response(200, text=self.skill_md)
        if host == "clawhub.ai":
            return self.clawhub(path)
        if host in REGISTRY_HOSTS:
            return httpx.Response(200, json={"skills": []})
        return self.github(host, path)

    def clawhub(self, path: str) -> httpx.Response:
        if path == "/api/v1/skills/acme-notes":
            owner = {"owner": {"handle": self.owner}} if self.owner else {}
            return httpx.Response(200, json={
                "skill": {"slug": "acme-notes", "displayName": "Acme Notes"}, "latestVersion": {"version": "1"}, **owner})
        if path == "/api/v1/download":
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("SKILL.md", self.skill_md)
            return httpx.Response(200, content=archive.getvalue())
        return httpx.Response(200, json={"items": []}) if path == "/api/v1/skills" else httpx.Response(404)

    def github(self, host: str, path: str) -> httpx.Response:
        md = "skills/acme-notes/SKILL.md"
        repo = "/".join(path.split("/")[2:4])
        if path == f"/repos/{repo}" and repo in GITHUB_REPOS:
            return httpx.Response(200, json={"default_branch": "main"})
        if path == f"/repos/{repo}/git/trees/main" and repo in GITHUB_REPOS:
            return httpx.Response(200, json={"sha": f"rev-{len(self.body)}", "tree": [
                {"path": md, "type": "blob", "mode": "100644", "size": len(self.skill_md)}]})
        if host == "raw.githubusercontent.com" and path.startswith(tuple(f"/{r}/" for r in GITHUB_REPOS)) and (
                path.split("/", 4)[-1] == md):
            return httpx.Response(200, text=self.skill_md)
        return httpx.Response(404)


@pytest.fixture
def web(monkeypatch, public_dns, _isolate_hermes_home):
    web = Web()
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")  # never ask a real `gh` for one
    monkeypatch.setattr("tools.skills_hub_http.create_ssrf_safe_client", web.client)
    monkeypatch.setattr("utils.url_safety.create_ssrf_safe_client", web.client)
    monkeypatch.setattr(cli_hub, "_console", Console(width=250, color_system=None))
    return web


@pytest.fixture
def dashboard(_isolate_hermes_home):
    pytest.importorskip("fastapi")
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    return TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})


def _hermes(monkeypatch, *argv) -> int:
    """`hermes <argv>` through the real entry point; the exit code."""
    from hermes_cli.main import main

    monkeypatch.setattr(sys, "argv", ["hermes", *argv])
    try:
        main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _update() -> int:
    # Never run the real entry point with `update` in argv: it can turn into a self-update.
    return cli_hub.skills_command(Namespace(skills_action="update", name=None, force=False)) or 0


def _rpc(action, query=""):
    from tui_gateway import server

    return server._methods["skills.manage"](1, {"action": action, "query": query})


def _connector_rows(query: str) -> list[dict]:
    from tools.connectors.catalog_tool import _skill_rows

    return _skill_rows(query)


def _connector_meta(identifier: str):
    from tools.connectors.catalog import HostInstaller

    return HostInstaller().skill_meta(identifier)


def _connector_install(identifier: str) -> dict:
    """The settled row of ``manage_catalog`` install, on a card where the user approves whatever it offers."""
    import threading

    from tools.connectors import live
    from tools.connectors.catalog import apply_answer
    from tools.connectors.catalog_tool import manage_catalog

    def card(payload):
        offered = [{"name": t["name"], "status": "approved"} for t in payload["targets"] if t["state"] == "pending"]
        answer = {"targets": offered} if offered else {"settled_by": "continue"}

        def respond():
            if (operation := live.get("s1", payload["op_id"], profile_home=None)) is not None:
                apply_answer(operation, json.dumps(answer))

        threading.Timer(0.01, respond).start()

    reply = json.loads(manage_catalog({"action": "install", "items": [{"kind": "skill", "id": identifier}]},
                                      session_id="s1", connection_callback=card, card_surface=True))
    return reply["targets"][0]


def _slash(command: str) -> str:
    out = io.StringIO()
    cli_hub.handle_skills_slash(command, console=Console(file=out, width=250, color_system=None))
    return out.getvalue()


def _installed() -> dict:
    from tools.skills_hub import HubLockFile

    return HubLockFile().load()["installed"]


def _installed_text(name="acme-notes") -> str:
    from tools.skills_hub import SKILLS_DIR

    return (SKILLS_DIR / _installed()[name]["install_path"] / "SKILL.md").read_text(encoding="utf-8")


# --- search and browse ---

@pytest.mark.parametrize("index", ["no match", "unavailable"])
@pytest.mark.parametrize("surface", ["cli", "json", "slash", "tui", "dashboard", "connectors"])
def test_search_asks_the_other_sources_but_neither_registry(web, dashboard, monkeypatch, capsys, surface, index):
    if index == "unavailable":
        web.index = None

    def cli(*flags) -> str:
        assert _hermes(monkeypatch, "skills", "search", "lobe-notes", *flags) == 0
        return capsys.readouterr().out

    reply = {
        "cli": cli,
        "json": lambda: cli("--json"),
        "slash": lambda: _slash("/skills search lobe-notes"),
        "tui": lambda: json.dumps(_rpc("search", "nothing-has-this-name")["result"]),
        "dashboard": lambda: dashboard.get("/api/skills/hub/search", params={"q": "lobe-notes"}).text,
        "connectors": lambda: json.dumps(_connector_rows("lobe-notes")),
    }[surface]()

    assert LOBEHUB in web.hosts
    assert reply == '{"results": []}' if surface == "tui" else "lobehub/lobe-notes" in reply
    assert web.registry_hosts == []


@pytest.mark.parametrize("unsearched", [False, True])
@pytest.mark.parametrize("index", ["no match", "unavailable"])
def test_the_table_alone_keeps_a_registry_out_of_both_passes(web, monkeypatch, index, unsearched):
    """An invented registry the index covers: asked by the first pass without an index, else by the second."""
    from tools import skills_hub_search as search

    class AcmeRegistry(search.LobeHubSource):
        SOURCE_ID = "acme-registry"
        asked: list[str] = []

        def search(self, query, limit=10):
            self.asked.append(query)
            return []

    monkeypatch.setattr(search, "API_SOURCE_IDS", search.API_SOURCE_IDS | {"acme-registry"})
    monkeypatch.setattr(search, "_INDEX_MISS_FALLBACK_IDS", search._INDEX_MISS_FALLBACK_IDS | {"acme-registry"})
    if unsearched:
        monkeypatch.setitem(search._UNSEARCHED_REGISTRIES, "acme-registry", ("Acme", "acme-registry/<slug>"))
    if index == "unavailable":
        web.index = None
    search.unified_search("nothing-has-this-name", [search.HermesIndexSource(auth=search.GitHubAuth()), AcmeRegistry()])
    assert AcmeRegistry.asked == ([] if unsearched else ["nothing-has-this-name"])


@pytest.mark.parametrize("surface", ["cli", "tui"])
def test_browse_without_an_index_asks_neither_registry(web, monkeypatch, capsys, surface):
    web.index = None
    if surface == "cli":
        assert _hermes(monkeypatch, "skills", "browse", "--size", "100") == 0
    else:
        assert _rpc("browse")["result"]["total"] > 0
    assert LOBEHUB in web.hosts
    assert web.registry_hosts == []


@pytest.mark.parametrize("source, label, identifier", [
    ("skills-sh", "skills.sh", "skills-sh/<owner>/<repo>/<skill>"),
    ("skills.sh", "skills.sh", "skills-sh/<owner>/<repo>/<skill>"),
    ("clawhub", "ClawHub", "clawhub/<slug>")])
def test_naming_an_unsearched_registry_explains_and_sends_nothing(
        web, dashboard, monkeypatch, capsys, source, label, identifier):
    def explains(text: str) -> bool:
        return f"no longer sources skills from {label}" in text

    for argv in (["search", "notes"], ["browse"]):
        assert _hermes(monkeypatch, "skills", *argv, "--source", source) == 0
        assert explains(capsys.readouterr().out), argv
        assert explains(_slash(f"/skills {' '.join(argv)} --source {source}")), argv

    assert _hermes(monkeypatch, "skills", "search", "notes", "--source", source, "--json") == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == [] and explains(captured.err)

    reply = dashboard.get("/api/skills/hub/search", params={"q": "notes", "source": source})
    assert reply.status_code == 400 and explains(reply.json()["detail"])
    assert web.hosts == []


@pytest.mark.parametrize("index", ["available", "unavailable"])
def test_dashboard_offers_neither_registry_as_a_source(web, dashboard, index):
    if index == "unavailable":
        web.index = None
    searchable = {s["id"]: s["searchable"] for s in dashboard.get("/api/skills/hub/sources").json()["sources"]}
    assert not {"skills-sh", "clawhub"} & set(searchable)
    # The index stands in for the sources it covers; the others are always searchable.
    assert searchable["browse-sh"] and searchable["lobehub"] is (index == "unavailable")


# --- short names ---

SURFACES = ["install", "inspect", "tui-install", "tui-inspect", "preview", "scan", "connectors"]


def _look_up(surface, identifier, dashboard, monkeypatch) -> tuple:
    """``(answer, the answer when nothing is found)`` of a surface that takes an identifier."""
    def http_status() -> int:
        return dashboard.get(f"/api/skills/hub/{surface}", params={"identifier": identifier}).status_code

    ask, not_found = {
        "install": (lambda: _hermes(monkeypatch, "skills", "install", identifier, "--yes"), 1),
        "inspect": (lambda: _hermes(monkeypatch, "skills", "inspect", identifier), 0),
        "tui-install": (lambda: _rpc("install", identifier).get("error", {}).get("code"), 5031),
        "tui-inspect": (lambda: _rpc("inspect", identifier)["result"], {"info": {}}),
        "preview": (http_status, 404),
        "scan": (http_status, 404),
        "connectors": (lambda: _connector_meta(identifier), None),
    }[surface]
    return ask(), not_found


@pytest.mark.parametrize("surface", SURFACES)
def test_a_short_name_nothing_lists_asks_neither_registry(web, dashboard, monkeypatch, surface):
    answer, not_found = _look_up(surface, "acme-notes", dashboard, monkeypatch)
    assert answer == not_found
    assert web.registry_hosts == []
    assert _installed() == {}


@pytest.mark.parametrize("written", ["acme-notes/", "/acme-notes"])
@pytest.mark.parametrize("surface", SURFACES)
def test_a_stray_slash_does_not_turn_a_short_name_into_an_identifier(web, dashboard, monkeypatch, surface, written):
    answer, not_found = _look_up(surface, written, dashboard, monkeypatch)
    assert answer == not_found
    assert web.registry_hosts == []
    assert _installed() == {}


def test_a_short_name_found_elsewhere_is_not_looked_up_on_a_registry(web, monkeypatch):
    # The resolved identifier used to be offered to every adapter in turn, skills.sh before LobeHub.
    assert _hermes(monkeypatch, "skills", "install", "lobe-notes", "--yes") == 0
    assert _installed()["lobe-notes"]["source"] == "lobehub"
    assert web.registry_hosts == []


def test_a_clawhub_row_of_the_index_installs_by_the_identifier_it_shows(web, dashboard, monkeypatch, capsys):
    web.index = [CLAWHUB_ROW]
    rows = dashboard.get("/api/skills/hub/search", params={"q": "acme"}).json()["results"]
    assert rows == []
    assert _hermes(monkeypatch, "skills", "install", "acme-notes", "--yes") == 1
    assert "no longer sources skills" in capsys.readouterr().out
    assert web.registry_hosts == []
    assert _hermes(monkeypatch, "skills", "install", CLAWHUB_ID, "--yes") == 1
    assert "no longer sources skills from ClawHub" in capsys.readouterr().out
    assert _installed() == {} and web.registry_hosts == []


def _ask_by_short_name(surface, monkeypatch, capsys) -> str:
    """What ``surface`` tells the user who gives it ``acme-notes``; asserts that it did not go through."""
    if surface == "tui":
        reply = _rpc("install", "acme-notes")
        assert "error" in reply, reply
        return reply["error"]["message"]
    if surface == "connectors":
        row = _connector_install("acme-notes")
        assert row["state"] == "failed", row
        return row["detail"]
    assert _hermes(monkeypatch, "skills", surface, "acme-notes", *(["--yes"] if surface == "install" else [])) == (
        1 if surface == "install" else 0)
    return capsys.readouterr().out


@pytest.mark.parametrize("row, identifier, source", [
    (SKILLS_SH_ROW, SKILLS_SH_ID, "skills.sh"), (CLAWHUB_ROW, CLAWHUB_ID, "clawhub")], ids=["skills.sh", "clawhub"])
@pytest.mark.parametrize("surface", ["install", "inspect", "tui", "connectors"])
def test_a_short_name_only_a_registry_row_has_is_refused_with_its_identifier(
        web, monkeypatch, capsys, surface, row, identifier, source):
    web.index = [row]
    told = _ask_by_short_name(surface, monkeypatch, capsys)
    assert "no longer sources skills from" in told
    assert _installed() == {} and web.registry_hosts == []
    assert _hermes(monkeypatch, "skills", "install", identifier, "--yes") == 1
    assert "no longer sources skills" in capsys.readouterr().out
    assert _installed() == {} and web.registry_hosts == []


@pytest.mark.parametrize("registry_first", [True, False])
@pytest.mark.parametrize("row", [SKILLS_SH_ROW, {**CLAWHUB_ROW, "name": "acme-notes"}], ids=["skills.sh", "clawhub"])
@pytest.mark.parametrize("surface", ["install", "tui", "connectors"])
def test_a_short_name_github_has_too_resolves_to_github(
        web, monkeypatch, capsys, surface, row, registry_first):
    web.index = [row, GITHUB_ROW] if registry_first else [GITHUB_ROW, row]
    if surface == "tui":
        reply = _rpc("install", "acme-notes")
        assert reply.get("result", {}).get("installed"), reply
    elif surface == "install":
        assert _hermes(monkeypatch, "skills", "install", "acme-notes", "--yes") == 0
    else:
        assert _connector_install("acme-notes")["state"] == "connected"
    assert _installed()["acme-notes"]["source"] == "github"
    assert web.registry_hosts == []


def test_the_connectors_tool_installs_github_ids_and_hides_excluded_rows(web):
    web.index = [SKILLS_SH_ROW, CLAWHUB_ROW, GITHUB_ROW]
    [found] = _connector_rows("acme")
    assert found["id"] == GITHUB_ROW["identifier"]
    assert _connector_install(found["id"])["state"] == "connected"
    assert _installed()["acme-notes"]["source"] == "github"


# --- identifiers that name their source ---

def _look_up_everywhere(identifier, dashboard, monkeypatch) -> str:
    """Every surface, install last; the source the skill was installed from, or ""."""
    for surface in ("inspect", "preview", "scan", "connectors", "install"):
        _look_up(surface, identifier, dashboard, monkeypatch)
    return next((entry["source"] for entry in _installed().values()), "")


@pytest.mark.parametrize("identifier, registry, installed_from", [
    ("clawhub/acme-notes", None, ""),
    ("clawhub/@acme/acme-notes", None, ""),
    ("skills-sh/skills/acme-notes", None, ""),
    ("official/acme/acme-notes", None, ""),
    ("lobehub/lobe-notes", None, "lobehub"),
    ("browse-sh/shop.example/acme-notes", None, ""),
    ("well-known:https://site.example/.well-known/skills/acme-notes", None, "")])
def test_an_identifier_that_names_its_source_asks_no_other_registry(
        web, dashboard, monkeypatch, identifier, registry, installed_from):
    assert _look_up_everywhere(identifier, dashboard, monkeypatch) == installed_from
    assert set(web.registry_hosts) == (set() if identifier.startswith("@") else {registry} if registry else set())


@pytest.mark.parametrize("address, installed_from", [
    ("https://files.example/acme-notes/SKILL.md", "url"),
    ("http://files.example/acme-notes/SKILL.md", "url"),
    (" HTTPS://files.example/acme-notes/SKILL.md", "url"),
    ("https://site.example/.well-known/skills/acme-notes", ""),
    ("https://skills.sh/acme-notes/SKILL.md", ""),
    ("https://clawhub.ai/acme-notes/SKILL.md", "")])
def test_a_web_address_is_fetched_but_never_looked_up_on_a_registry(
        web, dashboard, monkeypatch, address, installed_from):
    assert _look_up_everywhere(address, dashboard, monkeypatch) == installed_from
    itself = httpx.URL(address.strip())
    assert web.registry_hosts == []
    if itself.host not in REGISTRY_HOSTS:
        assert itself.host in web.hosts


@pytest.mark.parametrize("identifier", [
    "acme/skills/acme-notes", "github/acme-kit/acme-notes", "lobehub/acme-kit/acme-notes"])
def test_plain_github_shorthand_resolves_without_registries(web, monkeypatch, identifier):
    assert _hermes(monkeypatch, "skills", "install", identifier, "--yes") == 0
    assert _installed()["acme-notes"]["source"] == "github"
    assert web.registry_hosts == []


@pytest.mark.parametrize("identifier", ["@acme/acme-notes", "clawhub/acme-notes", "skills-sh/acme/skills/acme-notes"])
def test_excluded_registry_identifiers_are_refused(web, monkeypatch, capsys, identifier):
    assert _hermes(monkeypatch, "skills", "install", identifier, "--yes") == 1
    assert "no longer sources skills" in capsys.readouterr().out
    assert _installed() == {} and web.registry_hosts == []


def test_an_identifier_of_another_source_is_not_called_a_short_name(web, monkeypatch, capsys):
    web.index = [CLAWHUB_ROW]  # the index matches rows with the source prefix ignored
    assert _hermes(monkeypatch, "skills", "install", "official/acme-notes", "--yes") == 1
    assert "short name" not in capsys.readouterr().out
    assert web.registry_hosts == []


# --- snapshot import ---

def _import_row(monkeypatch, tmp_path, row: dict) -> int:
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps({"skills": [row]}), encoding="utf-8")
    monkeypatch.setattr(cli_hub, "_confirm", lambda: True)
    return _hermes(monkeypatch, "skills", "snapshot", "import", str(snapshot))


@pytest.mark.parametrize("source, identifier", [
    ("clawhub", "acme-notes"), ("ClawHub", "acme-notes"), (" clawhub ", "acme-notes"), ("clawhub", "acme-notes/")])
def test_a_bare_slug_recorded_as_clawhub_is_refused_on_import(
        web, monkeypatch, tmp_path, source, identifier):
    monkeypatch.setattr("tools.skills_sync_bundled_ops.bundled_skill_for_install", lambda _identifier: "acme-notes")
    assert _import_row(monkeypatch, tmp_path, {"name": "acme-notes", "source": source, "identifier": identifier}) == 1
    assert _installed() == {} and web.registry_hosts == []


@pytest.mark.parametrize("source", [None, 7, ["clawhub"], "", "lobehub"])
def test_any_other_bare_slug_is_imported_as_a_short_name(web, monkeypatch, tmp_path, source):
    row = {"name": "lobe-notes", "source": source, "identifier": "lobe-notes"}
    assert _import_row(monkeypatch, tmp_path, row) == 0
    assert _installed()["lobe-notes"]["source"] == "lobehub"
    assert _import_row(monkeypatch, tmp_path, {**row, "name": "acme-notes", "identifier": "acme-notes"}) == 1
    assert "acme-notes" not in _installed()
    assert web.registry_hosts == []


# --- installed copies stay local; nothing is fetched from excluded registries ---


@pytest.mark.parametrize("identifier", [SKILLS_SH_ID, CLAWHUB_ID, "clawhub/@acme/acme-notes"])
def test_explicit_installs_from_excluded_registries_are_refused(web, monkeypatch, capsys, identifier):
    assert _hermes(monkeypatch, "skills", "install", identifier, "--yes") == 1
    assert "no longer sources skills" in capsys.readouterr().out
    assert _installed() == {} and web.hosts == []


@pytest.mark.parametrize("source", ["skills.sh", "skills-sh", "clawhub", "ClawHub"])
def test_check_and_update_leave_excluded_installs_alone_with_a_reason(web, monkeypatch, capsys, source):
    from tools.skills_guard import content_hash
    from tools.skills_hub import HubLockFile, SKILLS_DIR

    folder = SKILLS_DIR / "acme-notes"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text("# Acme notes, local copy\n", encoding="utf-8")
    HubLockFile().record_install("acme-notes", source, CLAWHUB_ID, "community", "pass",
                                 content_hash(folder), "acme-notes", ["SKILL.md"])
    original = (folder / "SKILL.md").read_text(encoding="utf-8")

    assert _hermes(monkeypatch, "skills", "check") == 0
    out = capsys.readouterr().out
    assert "Not checked" in out and "no longer sources skills" in out
    assert _update() == 0
    out = capsys.readouterr().out
    assert "Not updated" in out and "no longer sources skills" in out
    assert web.hosts == []
    assert (folder / "SKILL.md").read_text(encoding="utf-8") == original
