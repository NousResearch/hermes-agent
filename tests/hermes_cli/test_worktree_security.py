"""Security-focused integration tests for CLI worktree setup."""

import json
import subprocess
from pathlib import Path

import pytest


def _can_symlink():
    """Check if we can create symlinks (needs admin/dev-mode on Windows)."""
    import tempfile
    try:
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src"
            src.write_text("x")
            lnk = Path(d) / "lnk"
            lnk.symlink_to(src)
            return True
    except OSError:
        return False


@pytest.fixture
def git_repo(tmp_path):
    """Create a temporary git repo for testing real cli._setup_worktree behavior."""
    repo = tmp_path / "test-repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    (repo / "README.md").write_text("# Test Repo\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "Initial commit"], cwd=repo, check=True, capture_output=True)
    return repo


def _force_remove_worktree(info: dict | None) -> None:
    if not info:
        return
    subprocess.run(
        ["git", "worktree", "remove", info["path"], "--force"],
        cwd=info["repo_root"],
        capture_output=True,
        check=False,
    )
    subprocess.run(
        ["git", "branch", "-D", info["branch"]],
        cwd=info["repo_root"],
        capture_output=True,
        check=False,
    )


class TestWorktreeIncludeSecurity:
    def test_rejects_parent_directory_file_traversal(self, git_repo):
        import cli as cli_mod

        outside_file = git_repo.parent / "sensitive.txt"
        outside_file.write_text("SENSITIVE DATA")
        (git_repo / ".worktreeinclude").write_text("../sensitive.txt\n")

        info = None
        try:
            info = cli_mod._setup_worktree(str(git_repo))
            assert info is not None

            wt_path = Path(info["path"])
            assert not (wt_path.parent / "sensitive.txt").exists()
            assert not (wt_path / "../sensitive.txt").resolve().exists()
        finally:
            _force_remove_worktree(info)

    def test_rejects_parent_directory_directory_traversal(self, git_repo):
        import cli as cli_mod

        outside_dir = git_repo.parent / "outside-dir"
        outside_dir.mkdir()
        (outside_dir / "secret.txt").write_text("SENSITIVE DIR DATA")
        (git_repo / ".worktreeinclude").write_text("../outside-dir\n")

        info = None
        try:
            info = cli_mod._setup_worktree(str(git_repo))
            assert info is not None

            wt_path = Path(info["path"])
            escaped_dir = wt_path.parent / "outside-dir"
            assert not escaped_dir.exists()
            assert not escaped_dir.is_symlink()
        finally:
            _force_remove_worktree(info)

    @pytest.mark.skipif(not _can_symlink(), reason="Symlinks need elevated privileges")
    def test_rejects_symlink_that_resolves_outside_repo(self, git_repo):
        import cli as cli_mod

        outside_file = git_repo.parent / "linked-secret.txt"
        outside_file.write_text("LINKED SECRET")
        (git_repo / "leak.txt").symlink_to(outside_file)
        (git_repo / ".worktreeinclude").write_text("leak.txt\n")

        info = None
        try:
            info = cli_mod._setup_worktree(str(git_repo))
            assert info is not None

            assert not (Path(info["path"]) / "leak.txt").exists()
        finally:
            _force_remove_worktree(info)

    def test_allows_valid_file_include(self, git_repo):
        import cli as cli_mod

        (git_repo / ".env").write_text("SECRET=***\n")
        (git_repo / ".worktreeinclude").write_text(".env\n")

        info = None
        try:
            info = cli_mod._setup_worktree(str(git_repo))
            assert info is not None

            copied = Path(info["path"]) / ".env"
            assert copied.exists()
            assert copied.read_text() == "SECRET=***\n"
        finally:
            _force_remove_worktree(info)

    @pytest.mark.skipif(not _can_symlink(), reason="Symlinks need elevated privileges")
    def test_allows_valid_directory_include(self, git_repo):
        import cli as cli_mod

        assets_dir = git_repo / ".venv" / "lib"
        assets_dir.mkdir(parents=True)
        (assets_dir / "marker.txt").write_text("venv marker")
        (git_repo / ".worktreeinclude").write_text(".venv\n")

        info = None
        try:
            info = cli_mod._setup_worktree(str(git_repo))
            assert info is not None

            linked_dir = Path(info["path"]) / ".venv"
            assert linked_dir.is_symlink()
            assert (linked_dir / "lib" / "marker.txt").read_text() == "venv marker"
        finally:
            _force_remove_worktree(info)


class TestWorktreeIncludePlan:
    """The include planner shared by the CLI and Desktop (fixture: tests/fixtures/worktree_include_cases.json)."""

    def test_tracked_destination_is_never_overwritten(self, git_repo):
        import cli as cli_mod

        (git_repo / "settings.json").write_text('{"tracked": true}\n')
        subprocess.run(["git", "add", "settings.json"], cwd=git_repo, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "track settings"], cwd=git_repo, check=True, capture_output=True)
        (git_repo / "settings.json").write_text('{"local edit": true}\n')
        (git_repo / ".worktreeinclude").write_text("settings.json\n")

        info = None
        try:
            info = cli_mod._setup_worktree(str(git_repo), sync_base=False)
            assert info is not None
            assert (Path(info["path"]) / "settings.json").read_text() == '{"tracked": true}\n'
        finally:
            _force_remove_worktree(info)

    def test_failed_placement_is_named_in_the_cli_summary(self, git_repo, capsys):
        import cli as cli_mod

        # `gen` is a file at HEAD but a folder in the main checkout: gen/seed.txt cannot be placed.
        (git_repo / "gen").write_text("tracked\n")
        subprocess.run(["git", "add", "gen"], cwd=git_repo, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "gen"], cwd=git_repo, check=True, capture_output=True)
        subprocess.run(["git", "rm", "-q", "--cached", "gen"], cwd=git_repo, check=True, capture_output=True)
        (git_repo / "gen").unlink()
        (git_repo / "gen").mkdir()
        (git_repo / "gen" / "seed.txt").write_text("seed\n")
        (git_repo / ".worktreeinclude").write_text("gen/seed.txt\n")

        info = None
        try:
            info = cli_mod._setup_worktree(str(git_repo), sync_base=False)
            assert info is not None
            out = capsys.readouterr().out
            assert "Could not be placed" in out and "gen/seed.txt" in out
        finally:
            _force_remove_worktree(info)

    def test_plan_reports_missing_required_sensitive_and_optional(self, git_repo, tmp_path):
        from hermes_cli.worktree_ops import plan_worktree_includes, worktree_include_is_sensitive

        (git_repo / "local.cfg").write_text("x=1\n")
        (git_repo / ".env").write_text("TOKEN=***\n")
        (git_repo / ".worktreeinclude").write_text(
            "local.cfg\nlocal.cfg\n.env\nfixtures/required.db\n?fixtures/optional.db\n../escape.txt\n"
        )
        wt = tmp_path / "wt"
        wt.mkdir()

        items = plan_worktree_includes(str(git_repo), wt)
        assert [(i["action"], i["reason"]) for i in items if i["path"] == "local.cfg"] == [("copy", ""), ("skip", "duplicate")]
        plan = {item["path"]: item for item in items if item["reason"] != "duplicate"}
        assert not plan["local.cfg"]["sensitive"]
        assert plan[".env"]["action"] == "copy" and plan[".env"]["sensitive"]
        assert plan["fixtures/required.db"]["action"] == "missing"
        assert plan["fixtures/optional.db"]["action"] == "skip"
        assert plan["fixtures/optional.db"]["optional"] is True
        assert plan["../escape.txt"]["reason"] == "outside-repo"
        assert not any((wt / name).exists() for name in ("local.cfg", ".env"))  # planning copies nothing

        cases = json.loads((Path(__file__).parents[1] / "fixtures" / "worktree_include_cases.json").read_text())
        assert [c for c in cases["sensitive"] if not worktree_include_is_sensitive(c)] == []
        assert [c for c in cases["not_sensitive"] if worktree_include_is_sensitive(c)] == []


    @pytest.mark.require_symlinks
    def test_folders_and_aliases_never_expose_unapproved_secrets(self, git_repo, tmp_path):
        """A linked folder or an in-repo alias must not reach a credential-like file left unchecked."""
        from hermes_cli.worktree_ops import plan_worktree_includes

        (git_repo / "config").mkdir()
        (git_repo / "config" / ".env").write_text("TOKEN=synthetic\n")
        (git_repo / "config" / "app.json").write_text("{}\n")
        (git_repo / "cfg").symlink_to("config")
        (git_repo / "local.cfg").symlink_to("config/.env")
        (git_repo / "cache").mkdir()
        (git_repo / "notes.txt").write_text("n\n")
        (git_repo / ".worktreeinclude").write_text("config\ncfg\nconfig/.env\nlocal.cfg\ncache\nnotes.txt\n")
        wt = tmp_path / "wt"
        wt.mkdir()

        def actions(approve):
            return {i["path"]: i["action"] for i in plan_worktree_includes(str(git_repo), wt, approve)}

        held = actions([])
        assert held["config/.env"] == "review"
        assert held["config"] not in ("copy", "link") and held["cfg"] not in ("copy", "link")
        assert held["local.cfg"] not in ("copy", "link")
        assert (held["cache"], held["notes.txt"]) == ("link", "copy")  # safe inputs keep flowing
        ok = actions(["config/.env", "local.cfg"])
        assert (ok["config"], ok["cfg"], ok["local.cfg"]) == ("link", "link", "copy")
        cli = {i["path"]: i for i in plan_worktree_includes(str(git_repo), wt)}  # CLI: listing is consent
        assert cli["local.cfg"]["action"] == "copy" and cli["local.cfg"]["sensitive"]

    @pytest.mark.require_symlinks
    def test_links_nested_in_folders_never_expose_unapproved_secrets(self, git_repo, tmp_path, monkeypatch):
        """A symlink anywhere inside a linked folder (or chained through another folder) counts."""
        from hermes_cli import worktree_ops
        from hermes_cli.worktree_ops import plan_worktree_includes

        (git_repo / "config").mkdir()
        (git_repo / "config" / ".env").write_text("TOKEN=synthetic\n")
        (git_repo / "assets" / "deep").mkdir(parents=True)
        (git_repo / "assets" / "deep" / "env-link").symlink_to("../../config/.env")
        (git_repo / "hop").mkdir()
        (git_repo / "hop" / "conf").symlink_to("../config")
        (git_repo / "tools").mkdir()
        (git_repo / "tools" / "via").symlink_to("../hop")  # tools -> hop -> config/.env
        (git_repo / "cache").mkdir()
        (git_repo / "vendor" / "pkg").mkdir(parents=True)
        (git_repo / "vendor" / "pkg" / "c").symlink_to("../../cache")  # safe nested link
        (git_repo / ".worktreeinclude").write_text("config/.env\nassets\ntools\nvendor\n")
        wt = tmp_path / "wt"
        wt.mkdir()

        def plan(approve):
            return {i["path"]: i for i in plan_worktree_includes(str(git_repo), wt, approve)}

        held = plan([])
        for exposed in ("assets", "tools"):
            assert held[exposed]["action"] == "review", (exposed, held[exposed])
            assert held[exposed]["exposes"] == ["config/.env"]
        assert held["vendor"]["action"] == "link"  # safe nested links keep flowing
        assert {p: i["action"] for p, i in plan(["config/.env"]).items()} == {
            "config/.env": "copy", "assets": "link", "tools": "link", "vendor": "link"}
        # Bounded: a folder too large to check is held (fail closed) only while a secret is unchecked.
        monkeypatch.setattr(worktree_ops, "_INCLUDE_WALK_LIMIT", 1)
        assert plan([])["vendor"]["action"] == "review"
        assert plan(["config/.env"])["vendor"]["action"] == "link"

    def test_secret_folder_names_nested_secret_and_overlaps_never_fail(self, git_repo, tmp_path):
        """A checked secret folder waits on the nested secret it reaches; a file under a linked folder rides the link."""
        from hermes_cli.worktree_ops import _copy_worktree_includes, plan_worktree_includes

        (git_repo / ".aws").mkdir()
        (git_repo / ".aws" / "credentials").write_text("synthetic\n")
        (git_repo / "config").mkdir()
        (git_repo / "config" / "app.json").write_text("{}\n")
        (git_repo / ".worktreeinclude").write_text(".aws/credentials\n.aws\nconfig\nconfig/app.json\n")

        def plan(approve, wt):
            return {i["path"]: i for i in plan_worktree_includes(str(git_repo), wt, approve)}

        preview = plan([], tmp_path / "none")
        assert (preview[".aws"]["reason"], preview[".aws"].get("exposes")) == ("needs-approval", [".aws/credentials"])
        assert "exposes" not in preview[".aws/credentials"]
        assert plan([".aws"], tmp_path / "none")[".aws"]["reason"] == "exposes-unapproved"  # consent stays per file
        for approve in ([".aws", ".aws/credentials"], None):  # Desktop with both checked; CLI listing
            wt = tmp_path / f"wt-{approve is None}"
            wt.mkdir()
            done = {i["path"]: i for i in _copy_worktree_includes(str(git_repo), wt, approve)}
            assert [p for p, i in done.items() if i["reason"] == "failed"] == []
            assert done[".aws/credentials"]["reason"] == done["config/app.json"]["reason"] == "inside-linked"
            assert (wt / ".aws" / "credentials").read_text() == "synthetic\n"

    def test_desktop_remote_route_holds_back_unapproved_secrets(self, git_repo):
        from hermes_cli import web_git

        (git_repo / "local.cfg").write_text("x=1\n")
        (git_repo / ".env").write_text("TOKEN=synthetic\n")
        (git_repo / ".worktreeinclude").write_text("local.cfg\n.env\nfixtures/required.db\n")

        held = web_git.worktree_add(str(git_repo), {"name": "held"})
        actions = {i["path"]: i["action"] for i in held["includes"]}
        assert actions == {"local.cfg": "copy", ".env": "review", "fixtures/required.db": "missing"}
        assert (Path(held["path"]) / "local.cfg").read_text() == "x=1\n"
        assert not (Path(held["path"]) / ".env").exists()

        approved = web_git.worktree_add(str(git_repo), {"name": "ok", "approveSensitive": [".env"]})
        assert (Path(approved["path"]) / ".env").read_text() == "TOKEN=synthetic\n"

        # Converting an existing branch gets the same inputs and notices as a new branch.
        subprocess.run(["git", "branch", "feature-x"], cwd=git_repo, check=True, capture_output=True)
        converted = web_git.worktree_add(str(git_repo), {"existingBranch": "feature-x"})
        assert {i["path"]: i["action"] for i in converted["includes"]} == actions
        assert (Path(converted["path"]) / "local.cfg").read_text() == "x=1\n"
        assert not (Path(converted["path"]) / ".env").exists()


class TestWorktreeIncludeEncoding:
    """The include list and .gitignore are UTF-8 files; reading them with the
    locale default breaks Windows (cp1251/GBK mojibake or UnicodeDecodeError,
    swallowed at DEBUG so no include is copied), and a Notepad BOM glues to
    the first line on every platform."""


    def test_non_ascii_worktreeinclude_entry_copied(self, git_repo):
        import cli as cli_mod

        secret = git_repo / "секреты.env"
        secret.write_text("SECRET=***\n", encoding="utf-8")
        (git_repo / ".worktreeinclude").write_bytes(
            "# ключи агента\nсекреты.env\n".encode()
        )

        info = None
        try:
            info = cli_mod._setup_worktree(str(git_repo))
            assert info is not None
            assert (Path(info["path"]) / "секреты.env").exists()
        finally:
            _force_remove_worktree(info)

