"""Tests for the curator per-run report writer (run.json + REPORT.md).

Reports live under ``~/.hermes/logs/curator/{YYYYMMDD-HHMMSS}/`` alongside
the standard log dir, not inside the user's ``skills/`` data directory.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, UTC
from pathlib import Path

import pytest


@pytest.fixture
def curator_env(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with a skills/ dir + reset curator module state."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "skills").mkdir()
    (home / "logs").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    import importlib
    from agent import curator
    importlib.reload(curator)
    from tools import skill_usage
    importlib.reload(skill_usage)
    yield {"home": home, "curator": curator, "skill_usage": skill_usage}


def _make_llm_meta(**overrides):
    base = {
        "final": "short summary of the pass",
        "summary": "short summary",
        "model": "test-model",
        "provider": "test-provider",
        "tool_calls": [],
        "error": None,
    }
    base.update(overrides)
    return base




def test_write_run_report_creates_both_files(curator_env):
    """Each run writes both a run.json (machine) and a REPORT.md (human)."""
    curator = curator_env["curator"]
    start = datetime.now(UTC)

    run_dir = curator._write_run_report(
        started_at=start,
        elapsed_seconds=12.345,
        auto_counts={"checked": 5, "marked_stale": 1, "archived": 0, "reactivated": 0},
        auto_summary="1 marked stale",
        before_report=[],
        before_names=set(),
        after_report=[],
        llm_meta=_make_llm_meta(),
    )
    assert run_dir is not None
    assert run_dir.is_dir()
    assert (run_dir / "run.json").exists()
    assert (run_dir / "REPORT.md").exists()

    # The directory name is a timestamp under logs/curator/
    assert run_dir.parent == curator._reports_root()






def test_same_second_reruns_get_unique_dirs(curator_env):
    """If the curator somehow runs twice in the same second, the second
    report still gets its own directory rather than overwriting the first."""
    curator = curator_env["curator"]
    start = datetime(2026, 4, 29, 5, 33, 34, tzinfo=UTC)

    kwargs = dict(
        started_at=start,
        elapsed_seconds=1.0,
        auto_counts={"checked": 0, "marked_stale": 0, "archived": 0, "reactivated": 0},
        auto_summary="no changes",
        before_report=[],
        before_names=set(),
        after_report=[],
        llm_meta=_make_llm_meta(),
    )
    a = curator._write_run_report(**kwargs)
    b = curator._write_run_report(**kwargs)
    assert a != b
    assert a is not None and b is not None
    # Second dir has a numeric disambiguator suffix
    assert b.name.startswith(a.name)






# ---------------------------------------------------------------------------
# Cron job skill reference rewriting (curator ↔ cron integration)
# ---------------------------------------------------------------------------
#
# When the curator consolidates skill X into umbrella Y during a run, any
# cron job that listed X in its ``skills`` field would fail to load X at
# run time — the scheduler logs a warning and skips it, so the scheduled
# job runs without the instructions it was scheduled to follow. These
# tests verify that _write_run_report calls into cron.jobs to repair
# those references and records what it did in both run.json and
# cron_rewrites.json.


@pytest.fixture
def curator_env_with_cron(curator_env, monkeypatch):
    """Extend curator_env with an initialized + repointed cron.jobs module."""
    home = curator_env["home"]
    (home / "cron").mkdir(exist_ok=True)
    (home / "cron" / "output").mkdir(exist_ok=True)

    import importlib
    import cron.jobs as jobs_mod
    importlib.reload(jobs_mod)
    monkeypatch.setattr(jobs_mod, "HERMES_DIR", home)
    monkeypatch.setattr(jobs_mod, "CRON_DIR", home / "cron")
    monkeypatch.setattr(jobs_mod, "JOBS_FILE", home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs_mod, "OUTPUT_DIR", home / "cron" / "output")

    return {**curator_env, "jobs": jobs_mod}


def _write_managed_skill(env, name):
    skill = env["home"] / "skills" / name
    skill.mkdir()
    (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: example\n---\n", encoding="utf-8")
    env["skill_usage"].mark_agent_created(name)
    return skill


def test_curator_skips_pinned_consolidation_candidates(curator_env, monkeypatch):
    curator = curator_env["curator"]
    _write_managed_skill(curator_env, "pinned-procedure")
    assert curator_env["skill_usage"].set_pinned("pinned-procedure", True)
    prompts = []

    def review(prompt):
        prompts.append(prompt)
        return _make_llm_meta()

    monkeypatch.setattr(curator, "_run_llm_review", review)
    curator.run_curator_review(synchronous=True, consolidate=True)
    assert prompts == []
    assert "skipped (no candidates)" in curator.load_state()["last_run_summary"]


@pytest.mark.parametrize("approval_enabled", [False, True])
def test_curator_refuses_writes_after_a_skill_is_pinned(curator_env, monkeypatch, approval_enabled):
    from approval import write_approval as approval
    from model_tools import handle_function_call
    from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin

    curator = curator_env["curator"]
    usage = curator_env["skill_usage"]
    name = "report-procedure"
    directory = _write_managed_skill(curator_env, name)
    relative_path = "reports/example"
    alias = directory.parent / relative_path
    alias.parent.mkdir()
    directory.rename(alias)
    body = alias / "SKILL.md"
    original = body.read_text(encoding="utf-8") + "\nUse the source report.\n"
    body.write_text(original, encoding="utf-8")
    patch = {"action": "patch", "name": relative_path, "old_string": "Use the source report.",
             "new_string": "Verify the source report."}
    add_reference = {"action": "write_file", "name": relative_path,
                     "file_path": "references/guide.md", "file_content": "Keep the original report."}
    monkeypatch.setattr(approval, "write_approval_enabled", lambda subsystem: approval_enabled)
    results = []

    def review(_prompt):
        assert usage.set_pinned(name, True)
        token = set_current_write_origin(BACKGROUND_REVIEW)
        try:
            loaded = json.loads(handle_function_call("skill_view", {"name": relative_path}))
            assert loaded["success"], loaded
            results.append(json.loads(handle_function_call("skill_manage", patch)))
            results.append(json.loads(handle_function_call("skill_manage", {"operations": [add_reference]})))
        finally:
            reset_current_write_origin(token)
        return _make_llm_meta()

    monkeypatch.setattr(curator, "_run_llm_review", review)
    curator.run_curator_review(synchronous=True, consolidate=True)

    assert len(results) == 2
    for result in results:
        assert result.get("success") is False and "pinned" in result["error"], result
    assert not approval.list_pending(approval.SKILLS)
    assert body.read_text(encoding="utf-8") == original
    assert not (alias / "references" / "guide.md").exists()

    monkeypatch.setattr(approval, "write_approval_enabled", lambda subsystem: False)
    foreground = json.loads(handle_function_call("skill_manage", patch))
    assert foreground["success"], foreground
    assert "Verify the source report." in body.read_text(encoding="utf-8")


@pytest.mark.parametrize("approval_enabled", [False, True])
def test_consolidation_refuses_unmanaged_and_external_writes(curator_env, monkeypatch, approval_enabled):
    from approval import write_approval as approval
    from model_tools import handle_function_call
    from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin

    home = curator_env["home"]
    curator = curator_env["curator"]
    managed = _write_managed_skill(curator_env, "shared-procedure")
    unmanaged = home / "skills" / "manual-notes"
    external = home.parent / "vault" / "vendor-copy"
    for directory, name in ((unmanaged, "manual-procedure"), (external, "shared-procedure")):
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Example.\n---\n\nKeep the source record.\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        json.dumps({"skills": {"external_dirs": [str(external.parent)]}}), encoding="utf-8")
    monkeypatch.setattr(approval, "write_approval_enabled", lambda subsystem: approval_enabled)

    def write_reference(name, path="references/guide.md"):
        return {"action": "write_file", "name": name, "file_path": path, "file_content": "Keep a source record."}

    denied = []
    created = []

    def review(_prompt):
        token = set_current_write_origin(BACKGROUND_REVIEW)
        try:
            denied.append(json.loads(handle_function_call("skill_manage", write_reference("manual-notes"))))
            denied.append(json.loads(handle_function_call("skill_manage", write_reference("vendor-copy"))))
            denied.append(json.loads(handle_function_call("skill_manage", {"operations": [
                write_reference("shared-procedure"), write_reference("manual-notes", "references/batch.md"),
            ]})))
            monkeypatch.setattr(approval, "write_approval_enabled", lambda subsystem: False)
            created.append(json.loads(handle_function_call("skill_manage", {"operations": [
                {"action": "create", "name": "new-umbrella",
                 "content": "---\nname: new-umbrella\ndescription: Example.\n---\n\nKeep a source record.\n"},
                write_reference("new-umbrella"),
            ]})))
        finally:
            reset_current_write_origin(token)
        return _make_llm_meta()

    monkeypatch.setattr(curator, "_run_llm_review", review)
    curator.run_curator_review(synchronous=True, consolidate=True)

    assert len(denied) == 3
    for result in denied:
        assert result.get("success") is False and "local, curator-managed" in result["error"], result
    assert not approval.list_pending(approval.SKILLS)
    assert not any((directory / "references").exists() for directory in (managed, unmanaged, external))
    assert created[0]["success"], created
    assert (home / "skills" / "new-umbrella" / "references" / "guide.md").is_file()

    foreground = json.loads(handle_function_call("skill_manage", write_reference("vendor-copy")))
    assert foreground["success"], foreground
    assert (external / "references" / "guide.md").is_file()


def _stage_consolidation_write(env, monkeypatch, request):
    from approval import write_approval as approval
    from model_tools import handle_function_call
    from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin

    curator = env["curator"]
    monkeypatch.setattr(approval, "write_approval_enabled", lambda subsystem: subsystem == approval.SKILLS)
    staged = {}

    def review(_prompt):
        token = set_current_write_origin(BACKGROUND_REVIEW)
        try:
            staged.update(json.loads(handle_function_call("skill_manage", request)))
        finally:
            reset_current_write_origin(token)
        return _make_llm_meta()

    monkeypatch.setattr(curator, "_run_llm_review", review)
    curator.run_curator_review(synchronous=True, consolidate=True)
    assert staged.get("staged"), staged
    return staged["pending_id"]


@pytest.mark.parametrize("change,error", [("pin", "pinned"), ("ownership", "only local, curator-managed")])
def test_approving_consolidation_rechecks_current_skill_scope(curator_env, monkeypatch, change, error):
    from approval import write_approval as approval
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    name = "report-procedure"
    skill = _write_managed_skill(curator_env, name)
    usage = curator_env["skill_usage"]
    reference = {"action": "write_file", "name": name, "file_path": "references/guide.md",
                 "file_content": "Keep the original report."}
    request = reference if change == "pin" else {"operations": [reference]}
    pending = _stage_consolidation_write(curator_env, monkeypatch, request)

    if change == "pin":
        assert usage.set_pinned(name, True)
    else:
        usage.forget(name)
    rejected = handle_pending_subcommand(approval.SKILLS, ["approve", pending])
    assert error in rejected, rejected
    assert approval.get_pending(approval.SKILLS, pending) is not None
    assert not (skill / "references" / "guide.md").exists()

    if change == "pin":
        assert usage.set_pinned(name, False)
    else:
        usage.mark_agent_created(name)
    approved = handle_pending_subcommand(approval.SKILLS, ["approve", pending])
    assert "Approved 1" in approved, approved
    assert approval.get_pending(approval.SKILLS, pending) is None
    assert (skill / "references" / "guide.md").read_text(encoding="utf-8") == reference["file_content"]


@pytest.mark.parametrize("supporting_file", [False, True])
def test_approving_consolidation_refuses_changed_base_files(curator_env, monkeypatch, supporting_file):
    from approval import write_approval as approval
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    name = "report-procedure"
    skill = _write_managed_skill(curator_env, name)
    body = skill / "SKILL.md"
    reference = skill / "references" / "guide.md"
    reference.parent.mkdir()
    target = reference if supporting_file else body
    prefix = "" if supporting_file else body.read_text(encoding="utf-8")
    original = prefix + "\nUse the source report.\nRetain the record.\n"
    target.write_text(original, encoding="utf-8")
    patch = {"action": "patch", "name": name, "old_string": "Use the source report.",
             "new_string": "Verify the source report."}
    sibling = skill / "references" / "other.md"
    if supporting_file:
        patch["file_path"] = "references/guide.md"
        request = {"operations": [
            {"action": "write_file", "name": name, "file_path": "references/other.md", "file_content": "Check the date."},
            patch,
        ]}
    else:
        request = patch
    pending = _stage_consolidation_write(curator_env, monkeypatch, request)

    newer_text = original.replace("Retain the record.", "Keep the report and its attachments.")
    target.write_text(newer_text, encoding="utf-8")
    preview = handle_pending_subcommand(approval.SKILLS, ["diff", pending])
    assert "base files have changed" in preview, preview
    assert "Verify the source report." not in preview
    refused = handle_pending_subcommand(approval.SKILLS, ["approve", pending])
    assert "base files have changed" in refused, refused
    assert approval.get_pending(approval.SKILLS, pending) is not None
    assert target.read_text(encoding="utf-8") == newer_text
    assert not sibling.exists()

    target.write_text(original, encoding="utf-8")
    approved = handle_pending_subcommand(approval.SKILLS, ["approve", pending])
    assert "Approved 1" in approved, approved
    assert approval.get_pending(approval.SKILLS, pending) is None
    assert "Verify the source report." in target.read_text(encoding="utf-8")
    assert sibling.exists() is supporting_file


def test_curator_diff_renders_verified_full_rewrite_without_disk_fallback(curator_env, monkeypatch):
    from approval import write_approval as approval
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    name = "report-procedure"
    skill = _write_managed_skill(curator_env, name)
    body = skill / "SKILL.md"
    original = body.read_text(encoding="utf-8") + "\nRetain the original report.\n"
    body.write_text(original, encoding="utf-8")
    updated = original.replace("Retain the original report.", "Keep the verified report.")
    pending = _stage_consolidation_write(curator_env, monkeypatch, {
        "action": "patch", "name": name, "content": updated, "file_path": "references/unused.md",
    })

    def unexpected_disk_lookup(_name):
        pytest.fail("The diff renderer attempted to reread the verified target.")

    monkeypatch.setattr(approval, "_find_skill_path", unexpected_disk_lookup)
    preview = handle_pending_subcommand(approval.SKILLS, ["diff", pending])
    assert "--- a/SKILL.md" in preview
    assert "-Retain the original report." in preview
    assert "+Keep the verified report." in preview
    assert approval.get_pending(approval.SKILLS, pending) is not None
    assert body.read_text(encoding="utf-8") == original


def test_approved_consolidation_creates_managed_umbrella(curator_env, monkeypatch):
    from approval import write_approval as approval
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    _write_managed_skill(curator_env, "existing-procedure")
    name = "new-umbrella"
    pending = _stage_consolidation_write(curator_env, monkeypatch, {"name": name, "operations": [
        {"action": "create",
         "content": "---\nname: new-umbrella\ndescription: Example.\n---\n\nKeep the source report.\n"},
        {"action": "write_file", "file_path": "references/guide.md",
         "file_content": "Keep the original report."},
    ]})
    approved = handle_pending_subcommand(approval.SKILLS, ["approve", pending])

    assert "Approved 1" in approved, approved
    assert curator_env["skill_usage"].is_curator_managed(name)
    assert (curator_env["home"] / "skills" / name / "references" / "guide.md").is_file()


@pytest.mark.parametrize("dry_run", [False, True])
def test_curator_does_not_rewrite_cron_after_concurrent_skill_removal(curator_env_with_cron, monkeypatch, dry_run):
    curator = curator_env_with_cron["curator"]
    jobs = curator_env_with_cron["jobs"]
    home = curator_env_with_cron["home"]
    skill = _write_managed_skill(curator_env_with_cron, "foo")
    _write_managed_skill(curator_env_with_cron, "foo-umbrella")
    job = jobs.create_job(prompt="", schedule="every 1h", skills=["foo"], name="foo-watcher")

    def review(_prompt, **_kwargs):
        skill.rename(home / "moved-by-another-writer")
        return _make_llm_meta(
            final="Consolidated foo into foo-umbrella.",
            tool_calls=[{"name": "skill_manage", "arguments": {
                "action": "delete", "name": "foo", "absorbed_into": "foo-umbrella",
            }}],
        )

    monkeypatch.setattr(curator, "_run_llm_review", review)
    curator.run_curator_review(synchronous=True, dry_run=dry_run, consolidate=True)

    assert jobs.get_job(job["id"])["skills"] == ["foo"]
    run_dir = Path(curator.load_state()["last_report_path"])
    payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert payload["dry_run"] is dry_run
    assert payload["archived"] == []
    assert payload["counts"]["cron_jobs_rewritten"] == 0
    assert not (run_dir / "cron_rewrites.json").exists()


def test_curator_rewrites_cron_after_successful_archives(curator_env_with_cron, monkeypatch):
    from model_tools import handle_function_call
    from tools.context import propagate_context_to_thread
    from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin

    curator = curator_env_with_cron["curator"]
    jobs = curator_env_with_cron["jobs"]

    for name in ("foo", "intermediate", "foo-umbrella", "unrelated"):
        _write_managed_skill(curator_env_with_cron, name)
    job = jobs.create_job(
        prompt="",
        schedule="every 1h",
        skills=["foo"],
        name="foo-watcher",
    )

    def archive_skills():
        token = set_current_write_origin(BACKGROUND_REVIEW)
        try:
            for name, target in (("foo", "intermediate"), ("intermediate", "foo-umbrella")):
                result = json.loads(handle_function_call("skill_manage", {
                    "action": "delete", "name": name, "absorbed_into": target,
                }))
                assert result["success"], result
        finally:
            reset_current_write_origin(token)

    def review(_prompt):
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(propagate_context_to_thread(archive_skills)).result(timeout=10)
        return _make_llm_meta(
            final="Consolidated foo into unrelated.",
            tool_calls=[{"name": "skill_manage", "arguments": {
                "action": "delete", "name": "foo", "absorbed_into": "unrelated",
            }}],
        )

    monkeypatch.setattr(curator, "_run_llm_review", review)
    curator.run_curator_review(synchronous=True, consolidate=True)
    run_dir = Path(curator.load_state()["last_report_path"])

    # Cron job is rewritten on disk
    loaded = jobs.get_job(job["id"])
    assert loaded["skills"] == ["foo-umbrella"]
    assert loaded["skill"] == "foo-umbrella"

    # Rewrite is recorded in run.json
    payload = json.loads((run_dir / "run.json").read_text())
    assert payload["cron_rewrites"]["jobs_updated"] == 1
    assert {entry["name"]: entry["into"] for entry in payload["consolidated"]} == {
        "foo": "foo-umbrella", "intermediate": "foo-umbrella",
    }
    assert payload["counts"]["cron_jobs_rewritten"] == 1
    rewrites = payload["cron_rewrites"]["rewrites"]
    assert len(rewrites) == 1
    assert rewrites[0]["mapped"] == {"foo": "foo-umbrella"}

    # Separate cron_rewrites.json is written for convenience
    cron_file = run_dir / "cron_rewrites.json"
    assert cron_file.exists()
    detail = json.loads(cron_file.read_text())
    assert detail["jobs_updated"] == 1

    # Markdown surfaces the change
    md = (run_dir / "REPORT.md").read_text()
    assert "foo-watcher" in md
    assert "foo-umbrella" in md




