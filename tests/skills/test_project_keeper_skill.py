"""project-keeper helper: scaffolding, idempotent registration, sweep, index.

The ``hermes`` CLI is a boundary double that writes the two native tables the
helper reads, so the read path runs against a real SQLite file.
"""
import importlib.util
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = (Path(__file__).resolve().parents[2]
          / "optional-skills/productivity/project-keeper/scripts/project_keeper.py")


# The columns of hermes_cli/projects_db.py that the helper reads. A pre-sharing
# database is the same without project_agents.
LEGACY_SCHEMA = (
    "create table projects (id text primary key, slug text not null unique, name text not null,"
    " archived integer not null default 0);"
    "create table project_folders (project_id text, path text, is_primary integer not null default 0);"
    "create table project_meta (key text primary key, value text);")
SCHEMA = LEGACY_SCHEMA + "create table project_agents (project_id text, profile text);"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sql(db, *statements):
    con = sqlite3.connect(db)
    for statement in statements:
        con.executescript(statement)
    con.commit()
    con.close()


def _add(db, slug, folder, profile=None):
    folder.mkdir(parents=True, exist_ok=True)
    attach = f"insert into project_agents values ('{slug}', '{profile}');" if profile else ""
    _sql(db, f"insert into projects (id, slug, name) values ('{slug}', '{slug}', '{slug.title()}');"
             f"insert into project_folders values ('{slug}', '{folder.resolve()}', 1);" + attach)


@pytest.fixture
def pk(tmp_path, monkeypatch):
    """The helper on the default profile, with the CLI faked over the shared store."""
    mod = _load("project_keeper")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("TERMINAL_SANDBOX_DIR", raising=False)
    _sql(home / "projects.db", SCHEMA)
    calls = []

    def fake_hermes(*args):
        calls.append(args)
        root, profile = mod.profile_scope()
        con = sqlite3.connect(root / "projects.db")
        if args[:2] == ("project", "create"):
            slug = args[args.index("--slug") + 1]
            con.execute("insert into projects (id, slug, name) values (?, ?, ?)", (f"p_{slug}", slug, args[2]))
            con.execute("insert into project_folders values (?, ?, 1)", (f"p_{slug}", args[3]))
            con.execute("insert into project_agents values (?, ?)", (f"p_{slug}", profile))
        elif args[:2] == ("project", "archive"):
            con.execute("update projects set archived = 1 where slug = ?", (args[2],))
        con.commit()
        con.close()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mod, "hermes", fake_hermes)
    mod.calls = calls
    return mod


@pytest.fixture
def nova(pk, tmp_path, monkeypatch):
    """``<root>/profiles/nova``: returns (helper, root, profile home)."""
    root = tmp_path / "home"
    home = root / "profiles" / "nova"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return pk, root, home


def _creates(pk):
    return [c for c in pk.calls if c[:2] == ("project", "create")]


def test_slugify():
    spec = importlib.util.spec_from_file_location("project_keeper_plain", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.slugify("Rocket Quiz!") == "rocket-quiz"
    assert mod.slugify("***") == "project"


def test_new_scaffolds_registers_and_is_idempotent(pk, capsys):
    pk.main(["new", "Rocket Quiz", "--goal", "A space quiz"])
    folder = pk.default_root() / "rocket-quiz"
    card = (folder / "PROJECT.md").read_text()
    assert "name: Rocket Quiz" in card and 'goal: "A space quiz"' in card
    assert pk.registered() == {str(folder.resolve()): "rocket-quiz"}
    assert "rocket-quiz/" in (pk.default_root() / "PROJECTS.md").read_text()

    pk.main(["new", "Rocket Quiz"])
    assert len(_creates(pk)) == 1
    assert "exists: Rocket Quiz" in capsys.readouterr().out


def test_slug_collision_gets_a_suffix(pk, tmp_path):
    pk.main(["new", "Notes"])
    other = tmp_path / "elsewhere" / "notes"
    other.mkdir(parents=True)
    pk.main(["adopt", str(other), "--name", "Notes"])
    assert sorted(pk.registered().values()) == ["notes", "notes-2"]


def test_sweep_registers_unfiled_and_skips_empty(pk, capsys):
    root = pk.default_root()
    (root / "loose-thing").mkdir(parents=True)
    (root / "loose-thing" / "a.txt").write_text("x")
    (root / "empty").mkdir()
    (root / ".hidden").mkdir()
    pk.main(["sweep"])
    assert "1 new: Loose Thing (loose-thing)" in capsys.readouterr().out
    assert (root / "loose-thing" / "PROJECT.md").exists()
    pk.main(["sweep"])
    assert len(_creates(pk)) == 1


def test_sweep_never_overwrites_a_card(pk):
    folder = pk.default_root() / "kept"
    folder.mkdir(parents=True)
    (folder / "main.py").write_text("pass")
    (folder / "PROJECT.md").write_text("---\nname: My Own Title\n---\nmine\n")
    pk.main(["sweep"])
    assert (folder / "PROJECT.md").read_text().endswith("mine\n")
    assert _creates(pk)[0][2] == "My Own Title"


def test_sandbox_sweep_uses_the_container_workspace(pk):
    ws = pk.hermes_home() / "sandboxes" / "docker" / "profile_x-1" / "workspace"
    (ws / "number-guess").mkdir(parents=True)
    (ws / "number-guess" / "game.py").write_text("pass")
    (pk.hermes_home() / "sandboxes" / "docker" / "prompt-probe" / "workspace").mkdir(parents=True)
    pk.main(["sweep", "--sandbox"])
    assert pk.registered() == {str((ws / "number-guess").resolve()): "number-guess"}


def test_log_and_status(pk):
    pk.main(["new", "Alpha"])
    pk.main(["log", "alpha", "did a thing"])
    pk.main(["status", "alpha", "done"])
    card = (pk.default_root() / "alpha" / "PROJECT.md").read_text()
    assert "did a thing" in card and "status: done" in card
    assert ("project", "archive", "alpha") in pk.calls
    assert "| done | Alpha |" in (pk.default_root() / "PROJECTS.md").read_text()


def test_unknown_slug_fails_loud(pk):
    with pytest.raises(SystemExit, match="no project 'nope'"):
        pk.main(["log", "nope", "x"])


def test_missing_cli_fails_loud(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("project_keeper_nocli", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.delenv("HERMES_BIN", raising=False)
    monkeypatch.setattr(mod.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit, match="hermes CLI not found"):
        mod.hermes("project", "list")


def test_named_profile_reads_the_shared_store(nova, tmp_path, capsys):
    pk, root, home = nova
    _add(root / "projects.db", "shared-one", tmp_path / "shared-one", "nova")
    _sql(home / "projects.db", SCHEMA)  # stale pre-sharing file, already imported
    _add(home / "projects.db", "stale", tmp_path / "stale", "nova")
    _sql(root / "projects.db", "insert into project_meta values ('migrated_profile:nova', 'x');")
    pk.main(["list"])
    out = capsys.readouterr().out
    assert "shared-one" in out and "stale" not in out
    pk.main(["new", "Fresh"])
    assert "Fresh" in (home / "projects" / "PROJECTS.md").read_text()
    assert str((home / "projects" / "fresh").resolve()) in pk.registered()


def test_profiles_only_see_their_own_projects(nova, tmp_path, capsys):
    pk, root, _ = nova
    _add(root / "projects.db", "mine", tmp_path / "mine", "nova")
    _add(root / "projects.db", "theirs", tmp_path / "theirs", "default")
    pk.main(["list"])
    out = capsys.readouterr().out
    assert "mine" in out and "theirs" not in out
    assert list(pk.registered().values()) == ["mine"]
    # Slugs are unique across the whole store, so another profile's slug is still taken.
    pk.main(["new", "Theirs"])
    assert "slug=theirs-2" in capsys.readouterr().out


@pytest.mark.parametrize("state", ["no-shared-store", "store-not-yet-imported"])
def test_unimported_profile_database_is_still_listed(nova, tmp_path, capsys, state):
    pk, root, home = nova
    if state == "no-shared-store":
        (root / "projects.db").unlink()
    _sql(home / "projects.db", LEGACY_SCHEMA)
    _add(home / "projects.db", "old-work", tmp_path / "old-work")
    pk.main(["list"])
    assert "old-work" in capsys.readouterr().out


def test_pre_sharing_database_belongs_to_default(pk, tmp_path, monkeypatch, capsys):
    db = pk.hermes_home() / "projects.db"
    db.unlink()
    _sql(db, LEGACY_SCHEMA)
    _add(db, "old-work", tmp_path / "old-work")
    pk.main(["list"])
    assert "old-work" in capsys.readouterr().out
    profile = pk.hermes_home() / "profiles" / "nova"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    assert pk.registered() == {}


def test_adopted_folders_outside_the_root_are_indexed(pk, tmp_path, capsys):
    repo = tmp_path / "code" / "my-repo"
    repo.mkdir(parents=True)
    pk.main(["adopt", str(repo)])
    index = pk.default_root() / "PROJECTS.md"
    assert f"`{repo.resolve()}`" in index.read_text()
    (repo / "PROJECT.md").unlink()
    capsys.readouterr()
    pk.main(["list"])
    assert "my-repo" in capsys.readouterr().out
    assert "| My Repo |" in index.read_text()  # name comes from the database


@pytest.mark.parametrize("custom_dir", [False, True])
def test_sandbox_sweep_finds_the_default_workspace(pk, tmp_path, monkeypatch, custom_dir):
    sandboxes = tmp_path / "boxes" if custom_dir else pk.hermes_home() / "sandboxes"
    if custom_dir:
        monkeypatch.setenv("TERMINAL_SANDBOX_DIR", str(sandboxes))
    ws = sandboxes / "docker" / "default" / "workspace"
    (ws / "tool").mkdir(parents=True)
    (ws / "tool" / "a.py").write_text("pass")
    (sandboxes / "docker" / "prompt-backend-probe" / "workspace").mkdir(parents=True)  # newer, empty
    if custom_dir:  # another profile's container in the shared directory
        (sandboxes / "docker" / "profile_nova-0123456789ab" / "workspace" / "theirs").mkdir(parents=True)
    pk.main(["sweep", "--sandbox"])
    assert list(pk.registered()) == [str((ws / "tool").resolve())]


@pytest.mark.platforms("posix")
def test_sandbox_sweep_stays_inside_the_workspace(pk, tmp_path):
    """The container controls the workspace; its links and index must not reach the host."""
    host = tmp_path / "host-repo"
    host.mkdir()
    pk.main(["adopt", str(host)])
    ws = pk.hermes_home() / "sandboxes" / "docker" / "default" / "workspace"
    (ws / "game").mkdir(parents=True)
    (ws / "game" / "a.py").write_text("pass")
    target = tmp_path / "host-file"
    (ws / "game" / "PROJECT.md").symlink_to(target)
    (ws / "PROJECTS.md").symlink_to(target)
    (ws / "escape").symlink_to(host, target_is_directory=True)
    pk.main(["sweep", "--sandbox"])
    assert not target.exists()
    (ws / "PROJECTS.md").unlink()
    pk.main(["sweep", "--sandbox"])
    index = (ws / "PROJECTS.md").read_text()
    assert "game/" in index and "host-repo" not in index and "escape" not in index
    with pytest.raises(SystemExit, match="symlink"):
        pk.main(["log", "game", "x"])


def test_cli_writes_to_the_profile_the_helper_reads(pk, monkeypatch):
    """A sticky `hermes profile use` must not redirect a default-profile create."""
    mod = _load("project_keeper_cli")
    seen = []
    monkeypatch.setenv("HERMES_BIN", "hermes")
    monkeypatch.setattr(mod.subprocess, "run", lambda argv, **kw: seen.append((argv, kw["env"]["HERMES_HOME"])))
    mod.hermes("project", "list")
    (mod.hermes_home() / "active_profile").write_text("nova\n")
    mod.hermes("project", "list")
    home = str(mod.hermes_home())
    assert seen == [(["hermes", "project", "list"], home),
                    (["hermes", "--profile", "default", "project", "list"], home)]


def test_new_and_adopt_print_the_native_id(pk, tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    pk.main(["new", "Alpha"])
    assert "slug=alpha  id=p_alpha " in capsys.readouterr().out
    for _ in range(2):
        pk.main(["adopt", str(repo)])
        assert "slug=repo  id=p_repo " in capsys.readouterr().out
    assert len(_creates(pk)) == 2


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("registered_as", ["sandboxes/docker/profile_x/workspace/foo", "code/foo"])
def test_container_path_resolves_to_the_host_registration(pk, tmp_path, capsys, registered_as):
    """``workspace/foo`` tail, or the unique folder name. A lookup writes nothing."""
    folder = tmp_path / registered_as
    _add(pk.hermes_home() / "projects.db", "foo", folder, "default")
    pk.main(["adopt", "/workspace/foo"])
    assert f"slug=foo  id=foo  folder={folder.resolve()}" in capsys.readouterr().out
    assert not pk.calls and not (folder / "PROJECT.md").exists()
    with pytest.raises(SystemExit, match="not a folder"):
        pk.main(["adopt", "/workspace/never-registered-anywhere"])


@pytest.mark.platforms("posix")
def test_ambiguous_container_path_lists_candidates(pk, tmp_path):
    for slug in ("one", "two"):
        _add(pk.hermes_home() / "projects.db", slug, tmp_path / slug / "foo", "default")
    with pytest.raises(SystemExit) as exc:
        pk.main(["adopt", "/workspace/foo"])
    for slug in ("one", "two"):
        assert f"slug={slug}  id={slug}  folder={(tmp_path / slug / 'foo').resolve()}" in str(exc.value)
    assert not pk.calls
