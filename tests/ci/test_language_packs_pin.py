import base64
import subprocess

import pytest

from scripts.ci import language_packs_pin as pin

OLD = "a" * 40
NEW = "b" * 40
ENTRY = f"name: hermes-language-packs\nsha: {OLD}\nrepo: https://github.com/NousResearch/hermes-language-packs\nversion: \"0.1.0\"\ndefault: false\n"
ENTRY += 'requires_hermes: ">=0.23.6"\nprovides_locales:\n  - de\n  - ja\n'
MANIFEST = ENTRY.replace("0.1.0", "0.1.1")


CORE_HEAD = "e" * 40
STALE = "c" * 40
STALE_PATCH = f"@@ -1,4 +1,4 @@\n-sha: {STALE}\n+sha: {OLD}\n-version: \"0.0.9\"\n+version: \"0.1.0\"\n"
BOT = {"login": "hermes-automation[bot]", "type": "Bot"}


def stale_pr(user=BOT, title=f"chore(catalog): pin hermes-language-packs to {OLD[:12]} (0.1.0)"):
    return {"number": 5, "user": user, "title": title, "base": {"ref": "main"},
            "head": {"ref": f"{pin.BRANCH}-{STALE}", "repo": {"full_name": pin.REPO}}}


def no_stage(entry):
    return None


class FakeGh:
    def __init__(self, branch_exists=False, entry=ENTRY, stale=None, patch=STALE_PATCH, commit_author=BOT):
        self.calls, self.pr = [], None
        self.entries = {CORE_HEAD: entry}
        if branch_exists:
            self.entries[f"{pin.BRANCH}-{OLD}"] = entry
        self.stale, self.patch, self.commit_author = stale, patch, commit_author

    @property
    def branch_exists(self):
        return f"{pin.BRANCH}-{OLD}" in self.entries

    def writes(self):
        return [c for c in self.calls if c[0] != "GET"]

    def __call__(self, method, path, **fields):
        self.calls.append((method, path, fields))
        if method == "GET" and path.endswith(pin.ENTRY):
            return {"content": base64.b64encode(self.entries[fields["ref"]].encode()).decode(), "sha": "blobsha"}
        if method == "GET" and "git/ref/heads/main" in path:
            return {"object": {"sha": CORE_HEAD}}
        if method == "GET" and path.endswith(f"/git/matching-refs/heads/{pin.BRANCH}-"):
            refs = [{"ref": f"refs/heads/{pin.BRANCH}-{OLD}"}] if self.branch_exists else []
            return refs + ([{"ref": f"refs/heads/{pin.BRANCH}-{STALE}"}] if self.stale else [])
        if method == "GET" and "/git/matching-refs/" in path:
            return [{"ref": f"refs/heads/{pin.BRANCH}-{OLD}"}] if self.branch_exists else []
        if method == "GET" and path.endswith("/pulls") and fields["head"].endswith(STALE):
            return [self.stale] if self.stale else []
        if method == "GET" and path.endswith("/files"):
            return [{"filename": pin.ENTRY, "status": "modified", "patch": self.patch}]
        if method == "GET" and path.endswith("/commits"):
            return [{"author": self.commit_author}]
        if method == "GET" and "/compare/" in path:
            return {"files": [{"filename": pin.ENTRY, "status": "modified"}]}
        if method == "GET" and path.endswith("/pulls"):
            return [self.pr] if self.pr else []
        if method == "POST" and path.endswith("/git/refs"):
            self.entries[fields["ref"].removeprefix("refs/heads/")] = self.entries[fields["sha"]]
        if method == "PUT" and path.endswith(pin.ENTRY):
            assert fields["branch"] in self.entries
            self.entries[fields["branch"]] = base64.b64decode(fields["content"]).decode()
        if method == "POST" and path.endswith("/pulls"):
            self.pr = {"number": 9, "head": {"repo": {"full_name": pin.REPO}},
                       "title": fields["title"], "body": fields["body"]}
            return self.pr
        if method == "PATCH" and path.endswith("/pulls/9"):
            self.pr.update(fields)
        return {}


def test_repin_changes_only_sha_and_version():
    assert pin.repin(ENTRY, NEW, "0.1.1") == ENTRY.replace(OLD, NEW).replace("0.1.0", "0.1.1")


def test_repin_refuses_an_entry_it_cannot_read():
    with pytest.raises(ValueError):
        pin.repin("name: x\n", NEW, "0.1.1")


def test_opens_a_pr_with_one_commit_on_the_fixed_branch():
    gh = FakeGh()
    assert pin.open_pin_pr(gh, NEW, MANIFEST, "+288 translated", stage=no_stage) == "opened PR #9"
    put = next(c for c in gh.calls if c[0] == "PUT")
    assert put[2]["branch"] == f"{pin.BRANCH}-{OLD}" and put[2]["sha"] == "blobsha"
    assert f"compare/{OLD}...{NEW}" in gh.calls[-1][2]["body"]
    assert base64.b64decode(put[2]["content"]).decode() == ENTRY.replace(OLD, NEW).replace("0.1.0", "0.1.1")
    created = next(c for c in gh.calls if c[0] == "POST" and c[1].endswith("/pulls"))
    assert "+288 translated" in created[2]["body"] and created[2]["base"] == "main"


def test_rerun_preserves_the_branch_and_updates_only_for_a_new_candidate():
    gh = FakeGh()
    assert pin.open_pin_pr(gh, NEW, MANIFEST, "", stage=no_stage) == "opened PR #9"
    gh.calls.clear()
    assert pin.open_pin_pr(gh, NEW, MANIFEST, "", stage=no_stage) == "PR #9 already up to date"
    assert not gh.writes()
    newer = "f" * 40
    manifest = MANIFEST.replace("0.1.1", "0.1.2")
    assert pin.open_pin_pr(gh, newer, manifest, "", stage=no_stage) == "updated PR #9"
    assert [method for method, _, _ in gh.writes()] == ["PUT", "PATCH"]
    assert gh.entries[CORE_HEAD] == ENTRY
    assert newer in gh.entries[f"{pin.BRANCH}-{OLD}"] and newer in gh.pr["body"]


def test_branch_creation_failure_is_not_a_reuse_signal():
    core = FakeGh()

    def gh(method, path, **fields):
        if method == "POST" and path.endswith("/git/refs"):
            raise subprocess.CalledProcessError(1, "gh")
        return core(method, path, **fields)

    with pytest.raises(subprocess.CalledProcessError):
        pin.open_pin_pr(gh, NEW, MANIFEST, "", stage=no_stage)
    assert all(method == "GET" for method, _, _ in core.calls)


@pytest.mark.parametrize("dry_run", [True, False])
def test_refuses_unrelated_branch_edits(tmp_path, monkeypatch, dry_run):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plugin-catalog").mkdir()
    (tmp_path / pin.ENTRY).write_text(ENTRY)
    core = FakeGh(branch_exists=True)

    def gh(method, path, **fields):
        if "/compare/" in path:
            return {"files": [{"filename": "another-file", "status": "modified"}]}
        return core(method, path, **fields)

    with pytest.raises(ValueError, match="unrelated changes"):
        pin.open_pin_pr(gh, NEW, MANIFEST, "", dry_run=dry_run, stage=no_stage)
    assert not core.writes()


@pytest.mark.parametrize("dry_run", [True, False])
def test_rejects_an_unexpected_pr_before_updating_the_branch(tmp_path, monkeypatch, dry_run):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plugin-catalog").mkdir()
    (tmp_path / pin.ENTRY).write_text(ENTRY)
    gh = FakeGh(branch_exists=True)
    gh.pr = {"head": {"repo": {"full_name": "other/repo"}}}
    with pytest.raises(ValueError, match="unexpected pin PR source"):
        pin.open_pin_pr(gh, NEW, MANIFEST, "", dry_run=dry_run, stage=no_stage)
    assert not gh.writes()


def test_nothing_to_do_when_already_pinned():
    gh = FakeGh()
    assert "nothing to do" in pin.open_pin_pr(gh, OLD, ENTRY, "", stage=no_stage)
    assert not any(c[0] in ("PUT", "POST", "PATCH") for c in gh.calls)


def test_dry_run_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    entry = tmp_path / pin.ENTRY
    entry.parent.mkdir()
    entry.write_text(ENTRY)
    gh = FakeGh()
    assert pin.open_pin_pr(gh, NEW, MANIFEST, "x", dry_run=True, stage=no_stage).startswith("DRY RUN")
    assert not gh.writes()
    assert entry.read_text() == ENTRY


def test_rejects_a_short_sha():
    with pytest.raises(ValueError):
        pin.open_pin_pr(FakeGh(), "abc123", MANIFEST, "", stage=no_stage)

def test_unchanged_version_does_not_ship_tooling_commits():
    gh = FakeGh()
    assert "no newer" in pin.open_pin_pr(gh, NEW, ENTRY, "", stage=no_stage)
    assert all(call[0] == "GET" for call in gh.calls)


def test_private_pack_cannot_be_proposed():
    with pytest.raises(ValueError, match="internal pack"):
        pin.propose(lambda method, path: {"visibility": "internal"}, False, stage=no_stage)


def test_version_is_read_at_the_exact_proposed_commit():
    core = FakeGh()

    def gh(method, path, **fields):
        if path == f"repos/{pin.PACKS}":
            return {"visibility": "public"}
        if path == f"repos/{pin.PACKS}/git/ref/heads/main":
            return {"object": {"sha": NEW}}
        if path == f"repos/{pin.PACKS}/contents/plugin.yaml":
            assert fields == {"ref": NEW}
            return {"content": base64.b64encode(ENTRY.replace("0.1.0", "0.1.1").encode()).decode()}
        if path == f"repos/{pin.PACKS}/contents/{pin.SOURCE_SHA}":
            assert fields == {"ref": NEW}
            return {"content": base64.b64encode(b"d" * 40 + b"\n").decode()}
        return core(method, path, **fields)

    assert "opened PR" in pin.propose(gh, False, stage=no_stage)
    body = next(fields for method, path, fields in core.calls if method == "POST" and path.endswith("/pulls"))["body"]
    assert f"compare/{'d' * 40}...{CORE_HEAD}" in body
    update = next(fields for method, _, fields in core.calls if method == "PUT")
    assert NEW in base64.b64decode(update["content"]).decode()

@pytest.mark.parametrize("before,after", [("0.23.6", "0.24.0"), ("  - ja", "  - ja\n  - fr")])
def test_metadata_change_needs_a_manual_catalog_update(before, after):
    gh = FakeGh()
    with pytest.raises(ValueError, match="manually"):
        pin.open_pin_pr(gh, NEW, MANIFEST.replace(before, after), "", stage=no_stage)
    assert all(method == "GET" for method, _, _ in gh.calls)


def test_a_rejected_staging_check_proposes_nothing():
    gh = FakeGh()

    def stage(entry):
        assert entry == ENTRY.replace(OLD, NEW).replace("0.1.0", "0.1.1")
        raise ValueError("native staging rejects the proposed pin: undeclared data files")

    with pytest.raises(ValueError, match="native staging"):
        pin.open_pin_pr(gh, NEW, MANIFEST, "", stage=stage)
    assert not gh.writes()


def test_staging_fails_closed_without_the_native_helper(tmp_path, monkeypatch):
    monkeypatch.setattr(pin, "STAGING_HELPER", tmp_path / "language_packs.py")
    with pytest.raises(ValueError, match="refusing to propose"):
        pin.check_staging(ENTRY)


def test_a_manual_bump_closes_the_stranded_bot_proposal():
    gh = FakeGh(stale=stale_pr())
    assert pin.open_pin_pr(gh, OLD, ENTRY, "", stage=no_stage).endswith("closed stale proposals: #5")
    assert [(m, p.rsplit("/", 2)[-2:]) for m, p, _ in gh.writes()] == [
        ("POST", ["5", "comments"]), ("PATCH", ["pulls", "5"])]
    assert gh.writes()[-1][2] == {"state": "closed"}


@pytest.mark.parametrize("change", [
    {"stale": stale_pr(user={"login": "someone", "type": "User"})},
    {"stale": stale_pr(title="chore(catalog): pin hermes-language-packs by hand")},
    {"patch": STALE_PATCH + "+default: true\n"},
    {"commit_author": {"login": "someone", "type": "User"}},
])
def test_an_edited_or_human_proposal_stays_open(change):
    gh = FakeGh(**{"stale": stale_pr(), **change})
    assert "stale" not in pin.open_pin_pr(gh, OLD, ENTRY, "", stage=no_stage)
    assert not gh.writes()


def test_dry_run_only_reports_stale_proposals(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plugin-catalog").mkdir()
    (tmp_path / pin.ENTRY).write_text(ENTRY)
    gh = FakeGh(stale=stale_pr())
    assert pin.open_pin_pr(gh, OLD, ENTRY, "", dry_run=True, stage=no_stage).endswith("would close stale proposals: #5")
    assert not gh.writes()
