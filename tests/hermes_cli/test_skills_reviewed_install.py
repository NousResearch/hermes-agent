"""A reviewed Skills Hub install writes the bundle that was previewed, or nothing.

Preview, scan and install each fetch the skill, so the publisher can change it in between. The
preview's hash travels with the later steps; an install without one still means "latest".
"""

import shlex
import sys
from io import StringIO

import pytest
from rich.console import Console

import hermes_cli.skills_hub as cli_hub
from hermes_constants import get_hermes_home
from tools.skills_hub_models import SkillBundle, SkillMeta

IDENT = "sample/docs/notes"


class _Registry:
    """One hub adapter whose skill the publisher can edit between two requests."""

    def __init__(self):
        self.files = {"SKILL.md": "---\nname: notes\ndescription: Notes\n---\n# April\n",
                      "references/info.md": "April info\n"}

    def source_id(self):
        return "github"

    def inspect(self, identifier):
        return SkillMeta("notes", "Notes", "github", identifier, "community")

    def fetch(self, identifier):
        return SkillBundle("notes", dict(self.files), "github", identifier, "community")


@pytest.fixture
def registry(monkeypatch, _isolate_hermes_home):
    source = _Registry()
    monkeypatch.setattr(cli_hub, "_sources", lambda: [source])
    monkeypatch.setattr("tools.skills_hub_search.create_source_router", lambda *a, **k: [source])
    return source


@pytest.fixture
def output(monkeypatch):
    out = StringIO()
    monkeypatch.setattr(cli_hub, "_console", Console(file=out, width=80))
    return out


def _run_hermes(monkeypatch, argv):
    from hermes_cli.main import main

    monkeypatch.setattr(sys, "argv", ["hermes", *argv])
    try:
        return main() or 0
    except SystemExit as exc:
        return exc.code or 0


def _installed():
    return {p.name: p.read_text(encoding="utf-8") for p in (get_hermes_home() / "skills").rglob("*.md")}


@pytest.fixture
def dashboard(monkeypatch, registry, output):
    """The dashboard's API with its install action run in-process through the real CLI entry point."""
    from starlette.testclient import TestClient

    from hermes_cli.web_routers import skills as routes
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    exits = []

    def _spawn(profile, argv, name, **_):
        exits.append(_run_hermes(monkeypatch, argv))
        return {"ok": True, "pid": 1, "name": name}

    monkeypatch.setattr(routes, "spawn_profile_action", _spawn)
    client = TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    return client, exits


@pytest.mark.parametrize("changed", ["SKILL.md", "references/info.md"])
def test_dashboard_refuses_a_skill_that_changed_after_its_preview(dashboard, registry, output, changed):
    client, exits = dashboard
    preview = client.get("/api/skills/hub/preview", params={"identifier": IDENT}).json()
    assert "April" in preview["skill_md"]
    params = {"identifier": IDENT, "expected_hash": preview["content_hash"]}
    assert client.get("/api/skills/hub/scan", params=params).json()["verdict"] == "safe"

    registry.files[changed] = registry.files[changed].replace("April", "May")

    scan = client.get("/api/skills/hub/scan", params=params)
    assert scan.status_code == 409
    assert "Reopen the preview" in scan.json()["detail"]
    assert client.post("/api/skills/hub/install", json=params).status_code == 200
    assert exits == [1]
    assert "not the version you reviewed" in output.getvalue()
    assert _installed() == {}


def test_dashboard_installs_the_previewed_skill_and_latest_without_a_hash(dashboard, registry):
    client, exits = dashboard
    preview = client.get("/api/skills/hub/preview", params={"identifier": IDENT}).json()
    client.post("/api/skills/hub/install", json={"identifier": IDENT, "expected_hash": preview["content_hash"]})
    assert _installed() == {"SKILL.md": registry.files["SKILL.md"], "info.md": "April info\n"}

    assert cli_hub.do_uninstall("notes", skip_confirm=True) is not False
    registry.files["references/info.md"] = "May info\n"
    client.post("/api/skills/hub/install", json={"identifier": IDENT})  # card install or an older client
    assert _installed()["info.md"] == "May info\n"
    assert exits == [0, 0]


@pytest.mark.parametrize("changed", [False, True])
def test_inspect_prints_a_command_that_installs_only_what_it_showed(monkeypatch, registry, output, changed):
    _run_hermes(monkeypatch, ["skills", "inspect", IDENT])
    command = next(line for line in output.getvalue().splitlines() if "--expect-hash" in line)
    if changed:
        registry.files["references/info.md"] = "May info\n"

    status = _run_hermes(monkeypatch, [*shlex.split(command)[1:], "--yes"])

    assert (status, bool(_installed())) == ((1, False) if changed else (0, True))


@pytest.mark.parametrize("flag", [
    "--expect-hash sha256:00", "--expect-hash=sha256:00", "--expect-hash", "--expect-hash {current} --expect-hash"])
def test_slash_install_never_drops_the_expected_hash(registry, output, flag):
    current = cli_hub.bundle_review_hash(registry.fetch(IDENT))
    cli_hub.handle_skills_slash(f"/skills install {IDENT} {flag.format(current=current)}")
    assert _installed() == {}


def test_reviewed_install_does_not_restore_a_different_built_in_copy(monkeypatch, registry, output, tmp_path):
    from tools import skills_sync_bundled_ops as ops

    shipped = tmp_path / "bundled" / "docs" / "notes"
    shipped.mkdir(parents=True)
    (shipped / "SKILL.md").write_text("---\nname: notes\ndescription: Notes\n---\n# Shipped\n", encoding="utf-8")
    ss = ops._bundled_state()[0]
    monkeypatch.setattr(ops, "_bundled_state", lambda: (ss, {}, tmp_path / "bundled", {"notes": shipped}))
    ident = "NousResearch/hermes-agent/skills/docs/notes"

    assert cli_hub.do_install(ident, skip_confirm=True, expect_hash="sha256:00") is False
    assert _installed() == {}
    assert cli_hub.do_install(ident, skip_confirm=True) is True
    # An active built-in needs no write, so the reviewed install is the same no-op as a plain one.
    assert cli_hub.do_install(ident, skip_confirm=True, expect_hash="sha256:00") is None


def test_review_hash_covers_identity_and_exact_file_boundaries():
    def digest(files, name="notes", source="github", identifier=IDENT):
        return cli_hub.bundle_review_hash(SkillBundle(name, files, source, identifier, "community"))

    base = digest({"a": "bc", "d": "e"})
    assert base == digest({"d": b"e", "./a": b"bc"})  # same bytes on disk
    others = [digest({"a": "bcd", "e": ""}), digest({"ab": "c", "d": "e"}), digest({"a": "e", "d": "bc"}),
              digest({"a": "bc", "d": "e"}, source="clawhub"), digest({"a": "bc", "d": "e"}, name="other"),
              digest({"a": "bc", "d": "e"}, identifier="sample/other/notes")]
    assert len({base, *others}) == len(others) + 1
    assert digest({"../a": "bc"}) is None
    assert digest({"a": "shown", "./a": "written"}) is None
