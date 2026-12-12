# house: t_04714e3c — tests for the divergence ledger guard (they gate the gate)
"""Tests for the divergence ledger: parsing, drift, blast radius, pre-merge verdict.

The acceptance bar from card t_04714e3c: the seeded ledger parses over the real
divergence, the tree and ledger agree (drift clean), a PR over a ledger path without
the annotation is refused, and the pre-merge verdict says NO exactly when the merge
diff carries ledger paths. Git-dependent tests build tiny throwaway repos.

Card t_327591bb adds the blast-radius direction that parked five PRs: the PR gate
must judge the PR's OWN side (merge-base diff), so a head whose base predates main's
tip — folded or not — never inherits main's ledger-path commits.

Card t_f19ab9cf adds the ``house-deleted`` class: the fork deleted .github/workflows/
and .github/actions/ (Woodpecker is the CI), the ledger rows for those paths carry
``status: house-deleted``, and the guard must refuse any tree that tracks them again —
the sabotage suite below is the acceptance proof.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone, UTC
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import scripts.check_upstream_divergence as scud
from hermes_cli import pr_pipeline
from hermes_cli import update_upstream_gate as gate
from hermes_cli import upstream_divergence as ud


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=T", *args],
        cwd=str(repo), capture_output=True, text=True, check=True,
    )
    return proc.stdout


@pytest.fixture()
def sandbox(tmp_path: Path) -> Path:
    """A committed repo whose HEAD has a ledger covering `guarded.py`."""
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / ".upstream").mkdir()
    (tmp_path / ".upstream" / "divergence.yaml").write_text(
        "version: 1\n"
        "entries:\n"
        "  - path: guarded.py\n"
        "    card: t_deadbeef\n"
        "    intent: the house fixed a bug upstream never had\n"
        "    area: probe\n"
        "    date: 2026-12-07\n",
        encoding="utf-8",
    )
    # Marker built at runtime: a literal `# house:` line in this source would be scanned
    # as a real marker by git grep and fail the drift check against the real ledger.
    (tmp_path / "guarded.py").write_text("#" + " house: t_deadbeef — bug fix lives here\nX = 1\n",
                                         encoding="utf-8")
    (tmp_path / "free.py").write_text("Y = 2\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    return tmp_path


def _branch_off_head(repo: Path, name: str, edits: dict[str, str]) -> str:
    """A branch off HEAD carrying `edits` (path -> full new content)."""
    _git(repo, "checkout", "-qb", name)
    for rel, text in edits.items():
        (repo / rel).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", f"side changes on {name}")
    sha = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "checkout", "-q", "main")
    return sha


# ── the repo's own ledger: seeded, complete, drift-clean ────────────────────────

def test_repo_ledger_parses_and_is_seeded() -> None:
    entries = ud.load_ledger(REPO_ROOT)
    assert entries is not None and len(entries) >= 20, "ledger must cover the real divergence"
    for entry in entries:
        assert entry.path and entry.intent, entry
        assert entry.card.startswith("t_"), entry


def test_repo_ledger_and_markers_agree() -> None:
    entries = ud.load_ledger(REPO_ROOT)
    assert entries is not None
    markers = ud.scan_markers(REPO_ROOT)
    assert ud.drift_problems(entries, markers) == []


def test_repo_blast_radius_prints_intents_for_a_probe_edit() -> None:
    entries = ud.load_ledger(REPO_ROOT)
    assert entries is not None
    hits = ud.intersect(entries, ["hermes_cli/kanban_db_healer.py", "README.md"])
    assert "hermes_cli/kanban_db_healer.py" in hits
    assert "README.md" not in hits
    lines = "\n".join(ud.render_at_risk(hits))
    assert "house intent:" in lines  # the reviewer sees WHAT is at risk, not just paths


# ── parsing edge cases (fail closed on shape) ───────────────────────────────────

def test_parse_rejects_bad_shapes() -> None:
    with pytest.raises(ud.LedgerError, match="version"):
        ud.parse_ledger("version: 2\nentries:\n")
    with pytest.raises(ud.LedgerError, match="missing field"):
        ud.parse_ledger("version: 1\nentries:\n  - path: a.py\n    card: t_deadbeef\n")
    with pytest.raises(ud.LedgerError, match="card id"):
        ud.parse_ledger('version: 1\nentries:\n  - path: a.py\n    card: "nope"\n'
                        "    intent: x\n")
    with pytest.raises(ud.LedgerError, match="duplicate"):
        dup = ("version: 1\nentries:\n  - path: a.py\n    card: t_deadbeef\n    intent: x\n"
               "  - path: a.py\n    card: t_deadbeef\n    intent: y\n")
        ud.parse_ledger(dup)


def test_directory_entries_cover_children() -> None:
    entry = ud.Entry(path="docs/pipeline-prompts/", card="t_deadbeef", intent="x")
    assert entry.covers("docs/pipeline-prompts/decider.md")
    assert not entry.covers("docs/other.md")


def test_drift_flags_both_directions() -> None:
    entry = ud.Entry(path="a.py", card="t_deadbeef", intent="keep")  # marker missing
    other = ud.Entry(path="b.py", card="t_cafebabe", intent="keep")  # marker sits in a.py
    markers = {("a.py", "t_cafebabe"): [3]}  # marker without any ledger entry
    problems = ud.drift_problems([entry, other], markers)
    assert len(problems) == 3
    assert any("no `house: t_deadbeef`" in p for p in problems)
    assert any("no ledger entry" in p for p in problems)


# ── house-deleted class: paths the fork deleted on purpose (card t_f19ab9cf) ────
#
# The fork deleted .github/workflows/ and .github/actions/ — Woodpecker is the CI and
# a resurrected Actions file is a zombie-run factory. A `status: house-deleted` row
# inverts the marker promise: a deleted path carries no marker, so the forward marker
# demand is lifted for it, and in exchange ANY tree that tracks the path again fails
# the guard. The dangerous shape is the clean re-add (no text conflict), which no
# human ever sees — this class is what stops it mechanically.

_DELETED_LEDGER = (
    "version: 1\n"
    "entries:\n"
    "  - path: .github/workflows/\n"
    "    card: t_deadbeef\n"
    "    intent: fork runs Woodpecker; Actions must never return\n"
    "    area: ci-platform\n"
    "    date: 2026-12-11\n"
    "    status: house-deleted\n"
)


@pytest.fixture()
def deleted_sandbox(tmp_path: Path) -> Path:
    """A committed repo whose ledger house-deletes ``.github/workflows/``, tree clean."""
    _git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / ".upstream").mkdir()
    (tmp_path / ".upstream" / "divergence.yaml").write_text(_DELETED_LEDGER, encoding="utf-8")
    (tmp_path / "free.py").write_text("Y = 2\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base: Actions deleted")
    return tmp_path


def _resurrect_workflow(repo: Path) -> None:
    """The sabotage: upstream's merge re-adds a workflow, committed (the clean shape)."""
    (repo / ".github" / "workflows").mkdir(parents=True)
    (repo / ".github" / "workflows" / "ci.yaml").write_text("name: zombie\non: push\n",
                                                            encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "upstream re-adds a workflow")


def test_house_deleted_status_parses_and_needs_no_marker() -> None:
    entries = ud.parse_ledger(_DELETED_LEDGER)
    assert [e.status for e in entries] == ["house-deleted"]
    # Forward marker demand lifted: the deleted path has no marker to miss.
    assert ud.drift_problems(entries, {}) == []
    # Reverse direction stays unconditional: a stray marker is still unexplained.
    assert ud.drift_problems(entries, {("stray.py", "t_cafebabe"): [1]}) != []


def test_unknown_status_fails_closed() -> None:
    with pytest.raises(ud.LedgerError, match="status"):
        ud.parse_ledger(_DELETED_LEDGER.replace("house-deleted", "house-deletd"))


def test_deleted_path_guard_clean_tree_and_real_repo(deleted_sandbox: Path) -> None:
    assert ud.deleted_path_problems(ud.parse_ledger(_DELETED_LEDGER), deleted_sandbox) == []
    # The PR's own receipt: this tree must carry ZERO tracked files under the real
    # ledger's house-deleted rows — it is the tree the deletion PR just produced.
    real = ud.load_ledger(REPO_ROOT)
    assert real is not None
    deleted_rows = [e for e in real if e.status == ud.HOUSE_DELETED]
    assert {e.path for e in deleted_rows} >= {".github/workflows/", ".github/actions/"}
    assert ud.deleted_path_problems(real, REPO_ROOT) == []


def test_deleted_path_guard_reports_resurrection(deleted_sandbox: Path) -> None:
    _resurrect_workflow(deleted_sandbox)
    problems = ud.deleted_path_problems(ud.parse_ledger(_DELETED_LEDGER), deleted_sandbox)
    assert len(problems) == 1
    line = problems[0]
    assert ".github/workflows/" in line and "t_deadbeef" in line
    assert "1 file(s)" in line
    # The reviewer sees WHY the path may not return, not just that it did.
    assert "fork runs Woodpecker; Actions must never return" in line


def test_deleted_path_guard_fails_closed_when_git_cannot_answer(tmp_path: Path) -> None:
    # Not a git checkout: "cannot look" must never read as "clean".
    with pytest.raises(ud.LedgerError, match="ls-files"):
        ud.deleted_path_problems(ud.parse_ledger(_DELETED_LEDGER), tmp_path)


def test_guard_refuses_resurrection_end_to_end(deleted_sandbox: Path) -> None:
    """The card's acceptance sabotage: ledger row + committed re-add ⇒ the CI guard
    (run exactly as the Woodpecker divergence-guard step runs it) exits non-zero."""
    _resurrect_workflow(deleted_sandbox)
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_upstream_divergence.py"),
         "--drift", "--repo-dir", str(deleted_sandbox)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    assert proc.returncode != 0, proc.stdout + proc.stderr
    assert "house-deleted" in proc.stdout
    assert ".github/workflows/" in proc.stdout
    assert "zombie-run factory" not in proc.stdout  # the fixture's intent, not the repo's


# ── PR escape hatches ────────────────────────────────────────────────────────────

def test_pr_allows_label_annotation_or_sync_branch() -> None:
    assert ud.pr_allows({"labels": [{"name": ud.ANNOTATION}], "body": "", "head": {"ref": "x"}})
    assert ud.pr_allows({"labels": [], "body": "Annotation: upstream-touched", "head": {"ref": "x"}})
    assert ud.pr_allows({"labels": [], "body": "", "head": {"ref": "upstream-sync/2026-12-07"}})
    assert not ud.pr_allows({"labels": [], "body": "nothing here", "head": {"ref": "feature"}})


# ── pre-merge verdict on a real (throwaway) graph ────────────────────────────────

def test_premerge_blocks_ledger_overlap_allows_otherwise(sandbox: Path) -> None:
    dirty = _branch_off_head(sandbox, "side-dirty", {"guarded.py": "X = 2  # upstream rewrite\n"})
    ok, hits, note = ud.premerge_verdict(sandbox, dirty)
    assert not ok and note == "" and "guarded.py" in hits

    clean = _branch_off_head(sandbox, "side-clean", {"free.py": "Y = 3\n"})
    ok, hits, note = ud.premerge_verdict(sandbox, clean)
    assert ok and not hits and note == ""


def test_premerge_inactive_without_ledger_and_fails_closed_on_garbage(tmp_path: Path) -> None:
    ok, _, note = ud.premerge_verdict(tmp_path, "anything")
    assert ok and "inactive" in note

    sandbox_ledger = tmp_path / ".upstream"
    sandbox_ledger.mkdir()
    (sandbox_ledger / "divergence.yaml").write_text("version: 9\n", encoding="utf-8")
    ok, _, note = ud.premerge_verdict(tmp_path, "anything")
    assert not ok and "unreadable" in note


def test_premerge_fails_closed_when_git_cannot_answer(sandbox: Path) -> None:
    ok, _, note = ud.premerge_verdict(sandbox, "no/such/ref")
    assert not ok and "cannot measure" in note


# ── the updater-side gate: reason + sync branch + PR, never a silent merge ───────

class _FakeRun:
    def __init__(self, results: dict[str, int] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.results = results or {}

    def __call__(self, argv, **_kw):
        self.calls.append(list(argv))
        key = " ".join(str(a) for a in argv)
        rc = next((code for pat, code in self.results.items() if pat in key), 0)
        return subprocess.CompletedProcess(argv, rc, stdout="https://pr/1\n", stderr="nope\n")


def _blocked_setup(repo: Path) -> str:
    return _branch_off_head(repo, "side-dirty", {"guarded.py": "X = 2  # upstream rewrite\n"})


def test_gate_blocks_and_opens_sync_branch_and_pr(sandbox: Path, monkeypatch,
                                                  capsys) -> None:
    target = _blocked_setup(sandbox)
    monkeypatch.setattr(pr_pipeline, "resolve_repo", lambda **_kw: "elight/hermes-agent")
    run = _FakeRun()
    reason = gate.gate_upstream_move(["git"], sandbox, target, runner=run,
                                     now=datetime(2026, 12, 7, tzinfo=UTC))
    assert reason and "guarded.py" not in reason  # reason counts paths, names print out
    out = capsys.readouterr().out
    assert "guarded.py" in out and "house intent:" in out
    joined = [" ".join(c) for c in run.calls]
    assert any("push" in c and "upstream-sync/2026-12-07" in c for c in joined)
    assert any(c.startswith("gh pr create") and "--repo elight/hermes-agent" in c
               for c in joined)
    assert "## Rollback" in joined[-1]  # sync PRs carry the standing rollback plan too


def test_gate_allows_zero_ledger_merge(sandbox: Path, capsys) -> None:
    clean = _branch_off_head(sandbox, "side-clean", {"free.py": "Y = 3\n"})
    run = _FakeRun()
    reason = gate.gate_upstream_move(["git"], sandbox, clean, runner=run)
    assert reason is None
    assert run.calls == []  # allowed: no push, no gh, no side effects
    assert "zero ledger paths" in capsys.readouterr().out


def test_gate_blocks_when_push_machinery_fails(sandbox: Path) -> None:
    target = _blocked_setup(sandbox)
    run = _FakeRun({"push": 128})
    reason = gate.gate_upstream_move(["git"], sandbox, target, runner=run)
    assert reason  # the merge stays refused even when the PR leg is broken
    assert not any(" ".join(c).startswith("gh pr create") for c in run.calls)
    assert len(run.calls) == 2  # both branch attempts tried, then manual instructions


# ── the PR blast radius is the PR's own side (card t_327591bb) ─────────────────
#
# Five parked PRs (#180 #189 #206 #237 #37) went red because the CI gate diffed
# the PR head against main's TIP two-dot: main's commits after the PR's fork point
# appear reversed in that diff, so an untouched PR inherited main's ledger-path
# touches and the annotation gate fired on a clean PR. The fix under test: judge
# `base...head` (since the merge base — GitHub's own "Files changed" semantics).

_GUARDED_V2 = "#" + " house: t_deadbeef — bug fix lives here\nX = 2  # main moved on\n"


def _advance_main(repo: Path, edits: dict[str, str]) -> str:
    """New commits on main: the base moving out from under a parked PR."""
    _git(repo, "checkout", "-q", "main")
    for rel, text in edits.items():
        (repo / rel).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "main moves on")
    return _git(repo, "rev-parse", "HEAD").strip()


def _fold_main_in(repo: Path, branch: str, main_sha: str) -> str:
    """Merge main INTO the branch (the sanctioned additive fold — never a rebase)."""
    _git(repo, "checkout", "-q", branch)
    _git(repo, "merge", "-q", "--no-edit", main_sha)
    sha = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "checkout", "-q", "main")
    return sha


def _ci_verdict(repo: Path, monkeypatch, base_sha: str, head_sha: str,
                *, body: str = "", branch: str = "feature") -> tuple[int, str]:
    """Run the CI gate's main() against a fake PR record; returns (exit, stdout)."""
    pr = {"number": 7, "base": {"sha": base_sha}, "labels": [], "body": body,
          "head": {"ref": branch}}
    monkeypatch.setattr(pr_pipeline, "resolve_repo", lambda _repo=None, **_kw: "x/y")
    monkeypatch.setattr(scud, "_find_pr", lambda *_a, **_kw: pr)
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = scud.main(["--ci", "--repo", "x/y", "--pr", "7",
                        "--repo-dir", str(repo), "--sha", head_sha])
    return rc, buf.getvalue()


def test_pr_diff_is_the_prs_own_side(sandbox: Path) -> None:
    """Unit: merge-base diff never reports main's own commits as the PR's."""
    head = _branch_off_head(sandbox, "feature", {"free.py": "Y = 3\n"})
    base = _advance_main(sandbox, {"guarded.py": _GUARDED_V2})
    assert ud.pr_changed_files(sandbox, base, head) == ["free.py"]
    # The two-dot view the guard used to take DOES see main's edit — that was the bug.
    assert "guarded.py" in ud.changed_files(sandbox, base, head)


def test_parked_head_with_stale_base_passes_unannotated(sandbox: Path, monkeypatch) -> None:
    """Red→green (the #237 shape): clean PR, base older than main's tip, no
    annotation. Main's ledger-path commit must NOT be blamed on the PR."""
    head = _branch_off_head(sandbox, "feature", {"free.py": "Y = 3\n"})
    base = _advance_main(sandbox, {"guarded.py": _GUARDED_V2})
    rc, out = _ci_verdict(sandbox, monkeypatch, base, head)
    assert rc == 0, out
    assert "zero ledger paths" in out


def test_folded_head_passes(sandbox: Path, monkeypatch) -> None:
    """The card's go-condition: after merging origin/main in, the head must gate
    green — the fold commit itself adds no files to the blast radius."""
    _branch_off_head(sandbox, "feature", {"free.py": "Y = 3\n"})
    base = _advance_main(sandbox, {"guarded.py": _GUARDED_V2})
    folded = _fold_main_in(sandbox, "feature", base)
    rc, out = _ci_verdict(sandbox, monkeypatch, base, folded)
    assert rc == 0, out
    assert "zero ledger paths" in out


def test_own_ledger_rewrite_stays_red_folded_or_not(sandbox: Path, monkeypatch) -> None:
    """The ratchet still ratchets: a head whose OWN diff rewrites a ledger path is
    refused unannotated — unfolded, after folding main in, and as main keeps moving."""
    head = _branch_off_head(sandbox, "dirty", {"guarded.py":
                                               "# guarded rewrite\n" + _GUARDED_V2})
    main_tip = _git(sandbox, "rev-parse", "HEAD").strip()
    rc, out = _ci_verdict(sandbox, monkeypatch, main_tip, head, branch="dirty")
    assert rc == 1 and "guarded.py" in out and "house intent:" in out
    folded = _fold_main_in(sandbox, "dirty", _advance_main(sandbox, {"free.py": "Y = 9\n"}))
    rc, out = _ci_verdict(sandbox, monkeypatch, _git(sandbox, "rev-parse", "HEAD").strip(),
                          folded, branch="dirty")
    assert rc == 1 and "guarded.py" in out, out
    # ...and the documented escape hatches still let it through.
    rc, out = _ci_verdict(sandbox, monkeypatch, main_tip, head, branch="dirty",
                          body="Annotation: upstream-touched")
    assert rc == 0 and "reviewer has been shown" in out, out
    rc, out = _ci_verdict(sandbox, monkeypatch, main_tip, head,
                          branch="upstream-sync/2026-12-08")
    assert rc == 0, out


# ── the CI clone does not contain the base object (card t_97702c9c) ──────────
#
# The Woodpecker clone carries the PR ref plus its history — never main's newer
# tip — while GitHub's PR record reports that tip as the base. Any `git diff
# base...head` then died "fatal: Invalid revision range" and the guard failed
# closed on clean PRs: every open PR went red at once when main merged (pipelines
# 480/481/482 on 2026-12-08 09:23Z; PR #252 again in 513/532). The fix under test:
# fetch the base when the clone lacks it (GitHub serves fetch-by-sha for commits
# reachable from a ref; the fixture turns on the same uploadpack knob), stay fail
# closed when the object cannot be fetched at all, and print an actionable note
# when the resolved base is not an ancestor of head (the branch is behind main).

def _clone_single_branch(repo: Path, dest: Path, branch: str) -> Path:
    """Clone ONE branch through the file:// transport — the CI clone topology.

    A plain local-path clone must not be used here: it hardlinks the source's
    whole object store, so main's tip is present and the defect is invisible —
    the same artifact that makes the failure unreproducible in a dev's full clone.
    """
    _git(repo, "clone", "-q", "--single-branch", "-b", branch, repo.as_uri(), str(dest))
    return dest


def _allow_sha_want(repo: Path) -> None:
    """Turn on the uploadpack setting GitHub runs with for reachable commits."""
    _git(repo, "config", "uploadpack.allowReachableSHA1InWant", "true")


def _has_object(repo: Path, sha: str) -> bool:
    proc = subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"],
                          cwd=str(repo), capture_output=True,
                          text=True, encoding="utf-8", errors="replace", check=False)
    return proc.returncode == 0


def test_ci_fetches_base_absent_from_single_ref_clone(sandbox: Path, monkeypatch) -> None:
    """Red→green (pipelines 480/481/482): the PR head's clone never contained
    main's new tip. The guard must fetch the base and judge the PR's own diff —
    a clean PR stays green and the output says WHY the view is merge-base-based."""
    head = _branch_off_head(sandbox, "feature", {"free.py": "Y = 3\n"})
    _allow_sha_want(sandbox)
    clone = _clone_single_branch(sandbox, sandbox / "ci-clone", "feature")
    base = _advance_main(sandbox, {"guarded.py": _GUARDED_V2})
    # Premise: this is the CI topology — the clone cannot resolve the base yet.
    assert not _has_object(clone, base)
    rc, out = _ci_verdict(clone, monkeypatch, base, head)
    assert rc == 0, out
    assert "zero ledger paths" in out, out
    assert "behind main" in out, out  # the actionable note, not a silent pass
    assert _has_object(clone, base)   # the base arrived, it was not skipped


def test_ci_fails_closed_when_base_cannot_be_fetched(sandbox: Path, monkeypatch) -> None:
    """Fetch trouble stays fail closed — but with a reason and a remedy, not a
    raw `Invalid revision range`: main was rewritten past the base and the
    object is gone host-side, so neither fetch route can resolve it."""
    head = _branch_off_head(sandbox, "feature", {"free.py": "Y = 3\n"})
    clone = _clone_single_branch(sandbox, sandbox / "ci-clone", "feature")
    base = _advance_main(sandbox, {"free.py": "Y = 4\n"})
    # Rewrite main past the base (a force-push shape) and then destroy the object
    # host-side: expire unreachable reflog entries and prune, so no fetch route
    # can produce it — the faithful shape of "the fetch itself fails".
    fork = _git(sandbox, "merge-base", base, "feature").strip()
    _git(sandbox, "checkout", "-q", "main")
    _git(sandbox, "reset", "--hard", fork)
    (sandbox / "free.py").write_text("Y = 5\n", encoding="utf-8")
    _git(sandbox, "commit", "-qam", "main rewritten without the base")
    _git(sandbox, "reflog", "expire", "--expire-unreachable=now", "--all")
    _git(sandbox, "gc", "--prune=now", "-q")
    rc, out = _ci_verdict(clone, monkeypatch, base, head)
    assert rc == 1, out
    assert "cannot resolve" in out and base[:10] in out, out
    assert "Invalid revision range" not in out  # the old bare-git death is gone


def test_base_position_note_only_when_branch_is_behind(sandbox: Path) -> None:
    """No noise for a fresh or folded head; the note names the remedy otherwise."""
    head = _branch_off_head(sandbox, "feature", {"free.py": "Y = 3\n"})
    contained = _git(sandbox, "rev-parse", "main").strip()
    assert ud.base_position_note(sandbox, contained, head) == ""
    tip = _advance_main(sandbox, {"free.py": "Y = 9\n"})
    note = ud.base_position_note(sandbox, tip, head)
    assert "behind main" in note and "gh pr update-branch" in note


def test_ensure_revision_is_noop_when_object_present(sandbox: Path) -> None:
    """A full dev clone pays no fetch: resolvable means done."""
    sha = _git(sandbox, "rev-parse", "HEAD").strip()
    ud.ensure_revision(sandbox, sha)
    with pytest.raises(ud.LedgerError, match="cannot resolve"):
        ud.ensure_revision(sandbox, "0" * 40, remote="no/such/remote")
