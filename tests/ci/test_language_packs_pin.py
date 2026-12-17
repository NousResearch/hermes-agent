import base64
import subprocess

import pytest

from scripts.ci import language_packs_pin as pin

OLD = "a" * 40
NEW = "b" * 40
ENTRY = f"name: hermes-language-packs\nsha: {OLD}\nrepo: https://github.com/NousResearch/hermes-language-packs\nversion: \"0.1.0\"\ndefault: false\n"
ENTRY += 'requires_hermes: ">=0.23.6"\nprovides_locales:\n  - de\n  - ja\n'
MANIFEST = ENTRY.replace("0.1.0", "0.1.1")


class FakeGh:
    def __init__(self, existing_pr=None, branch_exists=False):
        self.calls, self.existing_pr, self.branch_exists = [], existing_pr, branch_exists

    def __call__(self, method, path, **fields):
        self.calls.append((method, path, fields))
        if method == "GET" and path.endswith(pin.ENTRY):
            return {"content": base64.b64encode(ENTRY.encode()).decode(), "sha": "blobsha"}
        if method == "GET" and "git/ref/heads/main" in path:
            return {"object": {"sha": "m" * 40}}
        if method == "GET" and "/git/matching-refs/" in path:
            return [{"ref": f"refs/heads/{pin.BRANCH}-{OLD}"}] if self.branch_exists else []
        if method == "GET" and "/compare/" in path:
            return {"files": [{"filename": pin.ENTRY, "status": "modified"}]}
        if method == "GET" and path.endswith("/pulls"):
            return [{"number": 7, "head": {"repo": {"full_name": pin.REPO}}, "title": "previous", "body": ""}] if self.existing_pr else []
        if method == "POST" and path.endswith("/pulls"):
            return {"number": 9}
        return {}


def test_repin_changes_only_sha_and_version():
    assert pin.repin(ENTRY, NEW, "0.1.1") == ENTRY.replace(OLD, NEW).replace("0.1.0", "0.1.1")


def test_repin_refuses_an_entry_it_cannot_read():
    with pytest.raises(ValueError):
        pin.repin("name: x\n", NEW, "0.1.1")


def test_opens_a_pr_with_one_commit_on_the_fixed_branch():
    gh = FakeGh()
    assert pin.open_pin_pr(gh, NEW, MANIFEST, "+288 translated") == "opened PR #9"
    put = next(c for c in gh.calls if c[0] == "PUT")
    assert put[2]["branch"] == f"{pin.BRANCH}-{OLD}" and put[2]["sha"] == "blobsha"
    assert f"compare/{OLD}...{NEW}" in gh.calls[-1][2]["body"]
    assert base64.b64decode(put[2]["content"]).decode() == ENTRY.replace(OLD, NEW).replace("0.1.0", "0.1.1")
    created = next(c for c in gh.calls if c[0] == "POST" and c[1].endswith("/pulls"))
    assert "+288 translated" in created[2]["body"] and created[2]["base"] == "main"


def test_a_rerun_preserves_the_branch_and_updates_the_open_pr():
    gh = FakeGh(existing_pr=True, branch_exists=True)
    assert pin.open_pin_pr(gh, NEW, MANIFEST, "") == "updated PR #7"
    assert not any(c[0] == "PATCH" and "git/refs" in c[1] for c in gh.calls)
    assert not any(c[0] == "POST" and c[1].endswith("/pulls") for c in gh.calls)


def test_branch_creation_failure_is_not_a_reuse_signal():
    core = FakeGh()

    def gh(method, path, **fields):
        if method == "POST" and path.endswith("/git/refs"):
            raise subprocess.CalledProcessError(1, "gh")
        return core(method, path, **fields)

    with pytest.raises(subprocess.CalledProcessError):
        pin.open_pin_pr(gh, NEW, MANIFEST, "")
    assert all(method == "GET" for method, _, _ in core.calls)


def test_refuses_unrelated_branch_edits():
    core = FakeGh(branch_exists=True)

    def gh(method, path, **fields):
        if "/compare/" in path:
            return {"files": [{"filename": "another-file", "status": "modified"}]}
        return core(method, path, **fields)

    with pytest.raises(ValueError, match="unrelated changes"):
        pin.open_pin_pr(gh, NEW, MANIFEST, "")
    assert not any(method in ("PUT", "PATCH") for method, _, _ in core.calls)


def test_nothing_to_do_when_already_pinned():
    gh = FakeGh()
    assert "nothing to do" in pin.open_pin_pr(gh, OLD, ENTRY, "")
    assert not any(c[0] in ("PUT", "POST", "PATCH") for c in gh.calls)


def test_dry_run_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    entry = tmp_path / pin.ENTRY
    entry.parent.mkdir()
    entry.write_text(ENTRY)
    gh = FakeGh()
    assert pin.open_pin_pr(gh, NEW, MANIFEST, "x", dry_run=True).startswith("DRY RUN")
    assert not gh.calls
    assert entry.read_text() == ENTRY


def test_rejects_a_short_sha():
    with pytest.raises(ValueError):
        pin.open_pin_pr(FakeGh(), "abc123", MANIFEST, "")

def test_unchanged_version_does_not_ship_tooling_commits():
    gh = FakeGh()
    assert "no newer" in pin.open_pin_pr(gh, NEW, ENTRY, "")
    assert all(call[0] == "GET" for call in gh.calls)


def test_private_pack_cannot_be_proposed():
    with pytest.raises(ValueError, match="internal pack"):
        pin.propose(lambda method, path: {"visibility": "internal"}, False)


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
        return core(method, path, **fields)

    assert "opened PR" in pin.propose(gh, False)
    update = next(fields for method, _, fields in core.calls if method == "PUT")
    assert NEW in base64.b64decode(update["content"]).decode()

@pytest.mark.parametrize("before,after", [("0.23.6", "0.24.0"), ("  - ja", "  - ja\n  - fr")])
def test_metadata_change_needs_a_manual_catalog_update(before, after):
    gh = FakeGh()
    with pytest.raises(ValueError, match="manually"):
        pin.open_pin_pr(gh, NEW, MANIFEST.replace(before, after), "")
    assert all(method == "GET" for method, _, _ in gh.calls)
