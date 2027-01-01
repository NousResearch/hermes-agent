"""Marketplace upgrades must not turn a personalized routine back into a template."""

import errno
import json
import os
import shutil
from pathlib import Path

import pytest

import hermes_time
import hermes_yaml as yaml
from cron import jobs
from hermes_cli.agent_catalog import RemovedAgentEntry
from hermes_cli.marketplace import lifecycle as market
from hermes_cli.marketplace import recall
from hermes_cli import profile_distribution as dist
from hermes_cli.marketplace.ownership import RECEIPT, read_baseline, release_skill
from tools import skill_revocation
from tui_gateway.launch_profile_policy import profile_config_scope
from utils import atomic_rename

PULSE = "5a03f8a7b2a4"
STORE = "cron/jobs.json"
SKILL = "skills/x-pulse-search/SKILL.md"
REFERENCE = "skills/x-pulse-search/references/sources.md"
SCRIPT = "skills/x-pulse-search/scripts/search.py"
OTHER = "skills/other/SKILL.md"


def put(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")
    return path


def package(
    tmp_path,
    version,
    *,
    extra=(),
    plugin=False,
    schedule="0 8 * * *",
    prompt=None,
    source="bundled:x-pulse",
    subdir="",
):
    stage = tmp_path / "source" / version
    declaration = (
        f"plugins: [{{name: former, ref: '{'a' * 40}', required: true}}]\n"
        if plugin
        else ""
    )
    put(
        stage,
        "distribution.yaml",
        f"name: x-pulse\nversion: '{version}'\n{declaration}",
    )
    for file in ("SOUL.md", "avatar.webp", SKILL, REFERENCE):
        put(stage, file, version)
    pulse = {
        "id": PULSE,
        "name": f"Daily X Pulse {version}",
        "prompt": prompt or f"Community report {version}",
        "schedule": schedule,
        "skills": ["x-pulse-search"],
        "deliver": "inbox",
    }
    put(stage, STORE, json.dumps({"jobs": [pulse, *extra]}))
    manifest = dist.read_manifest(stage, catalog=True)
    assert manifest is not None
    target = tmp_path / "staged" / version
    with profile_config_scope(target):
        return dist.stage_distribution(
            stage,
            target_dir=target,
            catalog_id="x-pulse",
            source=source,
            revision=version if source.startswith("bundled:") else version[0] * 40,
            subdir=subdir,
            override_name="my-copy",
            reviewed_plugins=manifest.plugins,
        ).target_dir


def install(tmp_path, stage):
    home = shutil.copytree(stage, tmp_path / "my-copy")
    put(
        home,
        "profile.yaml",
        "catalog_id: x-pulse\ncatalog_version: '1.0.0'\ndisplay_name: My Pulse\n",
    )
    (home / "assets").mkdir(exist_ok=True)
    (home / "avatar.webp").rename(home / "assets/avatar.webp")
    market.record_install(home, home)
    return home


def review_apply(home, stage, *, rollback=False, tier="community", **choices):
    preview = market.preview_update(home, stage, rollback=rollback, tier=tier)
    applied = market.apply_update(
        home,
        stage,
        expected_token=preview.token,
        rollback=rollback,
        tier=tier,
        **choices,
    )
    assert applied == preview
    return preview


def turn_on(home):
    with profile_config_scope(home), jobs.use_cron_store(home):
        jobs.resume_job(PULSE)


def personalize(home):
    with profile_config_scope(home), jobs.use_cron_store(home):
        jobs.update_job(
            PULSE,
            {
                "prompt": "Only stories about my local baseball team",
                "deliver": "local",
                "schedule": "30 19 * * 1-5",
                "timezone": "America/Denver",
            },
        )
        jobs.resume_job(PULSE)
        current = jobs.load_jobs()
        current[0].update(
            repeat={"times": 20, "completed": 9},
            last_status="ok",
            last_run_at="2026-01-01T00:00:00Z",
        )
        current.append({"id": "my-own", "prompt": "personal", "enabled": False})
        jobs.save_jobs(current)
        return jobs.load_jobs()


def committed_version(home):
    baseline = read_baseline(home)
    assert baseline is not None
    return baseline.version


def rows(home):
    return json.loads((home / STORE).read_bytes())["jobs"]


def test_x_pulse_refresh_keeps_personalization(tmp_path):
    old = package(tmp_path, "1.0.0")
    home = install(tmp_path, old)
    original, own = personalize(home)
    new = package(tmp_path, "2.0.0")
    preview = review_apply(home, new, tier="official")
    pulse, personal = rows(home)
    assert personal == own
    assert pulse == {**original, "name": "Daily X Pulse 2.0.0"}
    assert f"routine:{PULSE}:prompt" in preview.conflicts
    assert f"routine:{PULSE}:schedule" in preview.preserved
    assert preview.active_routines == (PULSE,)
    assert "baseball" not in (home / RECEIPT).read_text() + repr(preview)


def snapshot(home):
    return {
        path.relative_to(home): path.read_bytes()
        for path in home.rglob("*")
        if path.is_file()
    }


def test_migrated_x_pulse_cold_preview_and_opted_in_upgrade(tmp_path):
    # Use the shipped skills, real cron loader, version and stable ID. Nothing runs.
    source = Path(__file__).resolve().parents[2] / "agent-catalog/bundled/x-pulse"
    stage = tmp_path / "published"
    with profile_config_scope(stage):
        dist.stage_distribution(
            source,
            target_dir=stage,
            catalog_id="x-pulse",
            source="bundled:x-pulse",
            revision="1.0.0",
            override_name="my-copy",
        )
    home = install(tmp_path, stage)
    with profile_config_scope(home), jobs.use_cron_store(home):
        jobs.update_job(
            PULSE,
            {
                "prompt": "Watch the local team",
                "skills": ["x-pulse-search"],
                "timezone": "America/New_York",
                "schedule": "15 8 * * 1-5",
            },
        )
        jobs.resume_job(PULSE)
    original = rows(home)[0]
    assert original["enabled"] and original["deliver"] == "inbox"
    put(home, "config.yaml", "timezone: Europe/Paris\ndisplay:\n  theme: local\n")
    # Cold process reading config for the first time must not create a backup on preview.
    hermes_time.reset_cache()
    before = snapshot(home)
    review = market.preview_update(home, stage)
    assert snapshot(home) == before
    market.apply_update(home, stage, expected_token=review.token)
    assert rows(home) == [original]
    assert f"routine:{PULSE}:prompt" in review.preserved


def test_update_and_explicit_rollback_preserve_skills_soul_settings_and_retired_plugins(
    tmp_path,
):
    old = package(tmp_path, "1.0.0", plugin=True)
    home = install(tmp_path, old)
    new = package(tmp_path, "2.0.0")
    put(new, "config.yaml", "display: {}\n")
    put(new, "skills/x-pulse-search/references/new.md", "new reference")
    put(new, "skills/extra/SKILL.md", "new skill")
    user_paths = (
        "SOUL.md",
        REFERENCE,
        "skills/x-pulse-search/private.md",
        "skills/extra/SKILL.md",
        "plugins/former/plugin.yaml",
        "sessions/1.json",
        "memories/user.md",
        ".env",
        "config.yaml",
    )
    for path in user_paths:
        put(home, path, "# private note\n")
    before = snapshot(home)
    preview = market.preview_update(home, new)
    assert snapshot(home) == before
    assert preview.removed_dependencies == ("former",)
    assert set(preview.conflicts) == {"SOUL.md", REFERENCE, "skills/extra/SKILL.md"}
    market.apply_update(home, new, expected_token=preview.token)
    assert (home / SKILL).read_text() == "2.0.0"
    assert (home / "assets/avatar.webp").read_text() == "2.0.0"
    assert not (home / "avatar.webp").exists()
    assert (home / "skills/x-pulse-search/references/new.md").is_file()
    assert committed_version(home) == "2.0.0"
    installed = dist.read_manifest(home)
    assert (
        installed
        and installed.name == "my-copy"
        and installed.revision == "2.0.0"
        and not installed.plugins
    )
    assert "private" not in (home / RECEIPT).read_text()
    with pytest.raises(market.LifecycleError, match="explicit rollback"):
        market.preview_update(home, old)
    put(home, SKILL, "changed after update")
    rolled = review_apply(home, old, rollback=True)
    assert "skills/x-pulse-search/references/new.md" in rolled.retired
    assert (home / "skills/x-pulse-search/references/new.md").is_file()
    assert rows(home)[0]["prompt"] == "Community report 1.0.0"
    assert (home / SKILL).read_text() == "changed after update"
    assert all((home / path).read_text() == "# private note\n" for path in user_paths)


def test_new_routines_paused_deleted_not_recreated_and_id_collision_retained(tmp_path):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    own = {"id": "my-own", "prompt": "mine", "enabled": True}
    put(home, STORE, json.dumps({"jobs": [own]}))
    (home / SKILL).unlink()
    incoming = {"id": "fresh", "prompt": "new", "schedule": "every 2h"}
    new = package(tmp_path, "2.0.0", extra=[incoming, {**incoming, "id": "my-own"}])
    preview = review_apply(home, new, tier="official")
    assert {f"routine:{PULSE}", "routine:my-own", SKILL} <= set(preview.conflicts)
    original, added = rows(home)
    assert original == own
    assert added["id"] == "fresh" and added["state"] == "paused" and added["paused_at"]
    assert not added["enabled"] and added["next_run_at"] is None
    assert not (home / SKILL).exists()
    assert not review_apply(home, new, tier="official").changes
    assert rows(home) == [own, added]


def test_retired_routines_do_not_rewrite_or_remove_live_jobs(tmp_path):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    personalize(home)
    before = (home / STORE).read_bytes()
    new = package(tmp_path, "2.0.0")
    (new / STORE).unlink()
    preview = review_apply(home, new, tier="official")
    assert f"routine:{PULSE}" in preview.retired
    assert (home / STORE).read_bytes() == before


def test_refuse_live_or_mismatched_stage_and_unpaused_seeds(tmp_path):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    new = package(tmp_path, "2.0.0")
    with pytest.raises(market.LifecycleError, match="separate"):
        market.preview_update(home, home)
    pulse = rows(new)[0]
    put(new, STORE, json.dumps({"jobs": [{**pulse, "enabled": True}]}))
    with pytest.raises(market.LifecycleError, match="paused"):
        market.preview_update(home, new)
    put(home, "profile.yaml", "catalog_id: other\n")
    with pytest.raises(market.LifecycleError, match="does not match"):
        market.preview_update(home, new)


def test_no_ownership_receipt_adopts_only_exact_matches(tmp_path):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    (home / RECEIPT).unlink()
    (home / "distribution.yaml").unlink()
    edited = personalize(home)
    put(home, REFERENCE, "2.0.0")
    put(home, SKILL, "mine")
    preview = review_apply(home, package(tmp_path, "2.0.0"), tier="official")
    assert preview.legacy and f"routine:{PULSE}" in preview.conflicts
    assert rows(home) == edited
    adopted = dist.read_manifest(home)
    assert adopted and adopted.catalog_id == "x-pulse"
    review_apply(home, package(tmp_path, "3.0.0"), tier="official")
    assert (home / REFERENCE).read_text() == "3.0.0"
    assert (home / SKILL).read_text() == "mine" and rows(home) == edited


def test_review_scoped_to_copy_and_stage_rechecks_edits_but_accepts_runtime_progress(
    tmp_path,
):
    old = package(tmp_path, "1.0.0")
    home = install(tmp_path, old)
    other = install(tmp_path / "other", old)
    new = package(tmp_path, "2.0.0")
    review = market.preview_update(home, new)
    with pytest.raises(market.StalePreview):
        market.apply_update(other, new, expected_token=review.token)
    put(new, SKILL, "unreviewed")
    with pytest.raises(market.StalePreview):
        market.apply_update(home, new, expected_token=review.token)
    put(new, SKILL, "2.0.0")
    put(home, SKILL, "late edit")
    with pytest.raises(market.StalePreview):
        market.apply_update(home, new, expected_token=review.token)
    review = market.preview_update(home, new)
    (pulse,) = rows(home)
    pulse["repeat"]["completed"] = 11
    put(home, STORE, json.dumps({"jobs": [pulse]}))
    with jobs.use_cron_store(other):
        market.apply_update(home, new, expected_token=review.token)
        assert jobs.load_jobs()[0]["prompt"] == "Community report 1.0.0"
    assert rows(home)[0]["repeat"]["completed"] == 11
    assert (home / SKILL).read_text() == "late edit"


def test_official_update_keeps_a_running_routine_on_with_user_timing_and_new_prompt(
    tmp_path,
):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    with profile_config_scope(home), jobs.use_cron_store(home):
        jobs.update_job(
            PULSE,
            {
                "schedule": "0 9 * * *",
                "timezone": "Europe/Berlin",
                "jitter_seconds": 60,
            },
        )
        jobs.resume_job(PULSE)
    original = rows(home)[0]
    preview = review_apply(home, package(tmp_path, "2.0.0"), tier="official")
    (change,) = preview.routines
    assert change.active and not change.pauses and not change.can_keep
    updated = rows(home)[0]
    assert updated["prompt"] == "Community report 2.0.0"
    assert updated["jitter_seconds"] == 60
    for key in (
        "schedule",
        "schedule_display",
        "timezone",
        "next_run_at",
        "state",
        "enabled",
        "repeat",
    ):
        assert updated[key] == original[key]


@pytest.mark.parametrize("tier", ["community", "verified"])
def test_update_pauses_a_running_routine_it_changes_unless_the_user_keeps_it(
    tmp_path, tier
):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    turn_on(home)
    new = package(tmp_path, "2.0.0", schedule="*/5 * * * *")
    preview = market.preview_update(home, new, tier=tier)
    (change,) = preview.routines
    assert change.before == {
        "prompt": "Community report 1.0.0",
        "schedule": "0 8 * * *",
    }
    assert change.after == {
        "prompt": "Community report 2.0.0",
        "schedule": "*/5 * * * *",
    }
    assert change.active and change.pauses and change.can_keep
    other = shutil.copytree(home, tmp_path / "kept")
    review_apply(home, new, tier=tier)
    (paused,) = rows(home)
    assert not paused["enabled"] and paused["state"] == "paused"
    assert paused["paused_reason"].startswith("The agent update changed")
    assert paused["prompt"] == "Community report 2.0.0"
    with pytest.raises(market.StalePreview):
        review_apply(other, new, tier=tier, keep_running=["someone-elses"])
    review_apply(other, new, tier=tier, keep_running=[PULSE])
    (kept,) = rows(other)
    assert kept["enabled"] and kept["schedule"]["expr"] == "*/5 * * * *"


def test_an_update_that_pauses_a_claimed_routine_releases_its_claim(tmp_path):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    turn_on(home)
    new = package(tmp_path, "2.0.0")
    preview = market.preview_update(home, new)
    with profile_config_scope(home), jobs.use_cron_store(home):
        claimed = jobs.claim_job_for_fire(PULSE, return_job=True)
    assert isinstance(claimed, dict)
    kept = shutil.copytree(home, tmp_path / "kept")
    market.apply_update(home, new, expected_token=preview.token)
    (paused,) = rows(home)
    assert paused["state"] == "paused" and paused["fire_claim"] is None
    owner = claimed["fire_claim"]["by"]
    with profile_config_scope(home), jobs.use_cron_store(home):
        assert not jobs.heartbeat_fire_claim(PULSE, expected_owner=owner)
    review_apply(kept, new, keep_running=[PULSE])
    assert rows(kept)[0]["enabled"] and rows(kept)[0]["fire_claim"]["by"] == owner


def release(tmp_path, version, *changed, **job):
    """A release whose files and routine match every other one, except for the *changed* files."""
    stage = package(tmp_path, version, prompt="Report")
    for path in ("SOUL.md", "avatar.webp", SKILL, REFERENCE, SCRIPT, OTHER):
        put(stage, path, version if path in changed else "same")
    store = json.loads((stage / STORE).read_text())
    store["jobs"][0].update({"name": "Daily", **job})
    put(stage, STORE, json.dumps(store))
    return stage


def edit_jobs(home, *extra, **fields):
    with profile_config_scope(home), jobs.use_cron_store(home):
        jobs.update_job(PULSE, fields)
        jobs.save_jobs([*jobs.load_jobs(), *extra])


def enabled(home):
    return {job["id"] for job in rows(home) if job["enabled"]}


def test_update_leaves_a_routine_running_when_only_its_name_or_the_users_own_words_differ(
    tmp_path,
):
    home = install(tmp_path, release(tmp_path, "1.0.0"))
    turn_on(home)
    assert not review_apply(home, release(tmp_path, "2.0.0", name="New")).routines
    assert rows(home)[0]["enabled"] and rows(home)[0]["name"] == "New"
    edit_jobs(home, prompt="mine")
    new = release(tmp_path, "3.0.0", name="New", prompt="theirs")
    assert not review_apply(home, new).routines
    assert rows(home)[0]["enabled"] and rows(home)[0]["prompt"] == "mine"


@pytest.mark.parametrize("tier", ["community", "verified", "official"])
def test_a_changed_delivery_is_shown_and_pauses_the_running_routine(tmp_path, tier):
    home = install(tmp_path, release(tmp_path, "1.0.0", deliver="local"))
    turn_on(home)
    kept = shutil.copytree(home, tmp_path / "kept")
    new = release(tmp_path, "2.0.0", deliver="inbox")
    preview = review_apply(home, new, tier=tier)
    (row,) = preview.routines
    assert row.before == {"delivery": "local"} and row.after == {"delivery": "inbox"}
    assert preview.active_routines == (PULSE,)
    community = tier != "official"
    assert row.active and row.pauses == row.can_keep == community
    assert rows(home)[0]["deliver"] == "inbox"
    assert enabled(home) == (set() if community else {PULSE})
    if community:
        review_apply(kept, new, tier=tier, keep_running=[PULSE])
        assert enabled(kept) == {PULSE} and rows(kept)[0]["deliver"] == "inbox"


def test_a_changed_prompt_and_delivery_show_both_but_never_the_users_own_delivery(
    tmp_path,
):
    home = install(tmp_path, release(tmp_path, "1.0.0", deliver="local"))
    new = release(tmp_path, "2.0.0", prompt="New", deliver="inbox")
    (row,) = market.preview_update(home, new).routines
    assert row.before == {"prompt": "Report", "delivery": "local"}
    assert row.after == {"prompt": "New", "delivery": "inbox"}
    edit_jobs(home, deliver="telegram")
    (row,) = market.preview_update(home, new).routines
    assert row.before == {"prompt": "Report"} and row.after == {"prompt": "New"}


@pytest.mark.parametrize("spelled", [False, True])
def test_spelling_out_the_default_delivery_is_not_a_change(tmp_path, spelled):
    def default(version, spelled):
        stage = release(tmp_path, version, deliver="local")
        if not spelled:
            store = json.loads((stage / STORE).read_text())
            del store["jobs"][0]["deliver"]
            put(stage, STORE, json.dumps(store))
        return stage

    home = install(tmp_path, default("1.0.0", spelled))
    turn_on(home)
    before = rows(home)
    preview = review_apply(home, default("2.0.0", not spelled))
    assert not [key for key in preview.changes if key.startswith("routine:")]
    assert preview.active_routines == () and preview.routines == ()
    assert not preview.conflicts and rows(home) == before
    # The package still owns the delivery, so a later real change arrives, is shown and pauses.
    moved = review_apply(home, release(tmp_path, "3.0.0", deliver="inbox"))
    assert f"routine:{PULSE}:delivery" in moved.changes
    (row,) = moved.routines
    assert row.pauses and row.after == {"delivery": "inbox"}
    assert moved.active_routines == (PULSE,) and not enabled(home)
    assert rows(home)[0]["deliver"] == "inbox"


@pytest.mark.parametrize("tier", ["community", "verified", "official"])
@pytest.mark.parametrize("changed", [SKILL, SCRIPT, "SOUL.md"])
def test_a_changed_file_pauses_the_running_routine_that_uses_it(
    tmp_path, changed, tier
):
    home = install(tmp_path, release(tmp_path, "1.0.0"))
    new = release(tmp_path, "2.0.0", changed)
    quiet = market.preview_update(home, new, tier=tier)
    assert quiet.active_routines == () and quiet.routines == ()
    turn_on(home)
    kept = shutil.copytree(home, tmp_path / "kept")
    preview = review_apply(home, new, tier=tier)
    assert preview.active_routines == (PULSE,)
    if tier == "official":
        assert not preview.routines and enabled(home) == {PULSE}
        return
    (row,) = preview.routines
    assert row.files == (changed,) and row.pauses and row.can_keep
    assert row.before == row.after == {}
    assert not enabled(home) and "files it uses" in rows(home)[0]["paused_reason"]
    review_apply(kept, new, tier=tier, keep_running=[PULSE])
    assert enabled(kept) == {PULSE}
    assert (kept / changed).read_text() == (new / changed).read_text()


def test_a_skill_the_routine_does_not_use_or_the_user_edited_pauses_nothing(tmp_path):
    home = install(tmp_path, release(tmp_path, "1.0.0"))
    turn_on(home)
    preview = review_apply(home, release(tmp_path, "2.0.0", OTHER))
    assert OTHER in preview.changes
    assert not preview.routines and not preview.active_routines
    put(home, SCRIPT, "mine")
    preview = review_apply(home, release(tmp_path, "3.0.0", SCRIPT))
    assert SCRIPT in preview.conflicts and not preview.routines
    assert enabled(home) == {PULSE}


@pytest.mark.parametrize("names_it", ["prompt", "SOUL.md", SKILL])
def test_a_skill_named_by_what_the_routine_reads_counts_as_used(tmp_path, names_it):
    def linked(version, *changed):
        stage = release(tmp_path, version, *changed)
        if names_it == "prompt":
            store = json.loads((stage / STORE).read_text())
            store["jobs"][0]["prompt"] = "Then follow `other`."
            put(stage, STORE, json.dumps(store))
        else:
            put(stage, names_it, "Then follow `other`.")
        return stage

    home = install(tmp_path, linked("1.0.0"))
    turn_on(home)
    (row,) = review_apply(home, linked("2.0.0", OTHER)).routines
    assert row.files == (OTHER,) and not enabled(home)


def test_a_routine_that_lists_no_skills_may_use_them_all(tmp_path):
    home = install(tmp_path, release(tmp_path, "1.0.0"))
    turn_on(home)
    own = {"prompt": "Mine", "schedule": {"kind": "interval", "minutes": 60}}
    edit_jobs(
        home,
        {**own, "id": "own", "name": "Own", "enabled": True},
        {**own, "id": "script", "name": "S", "enabled": True, "no_agent": True},
    )
    preview = market.preview_update(home, release(tmp_path, "2.0.0", OTHER))
    assert [(row.id, row.files) for row in preview.routines] == [("own", (OTHER,))]
    # One review, one choice per routine.
    new = release(tmp_path, "3.0.0", "SOUL.md")
    assert {row.id for row in market.preview_update(home, new).routines} == {
        PULSE,
        "own",
    }
    review_apply(home, new, keep_running=["own"])
    assert enabled(home) == {"own", "script"}


def test_an_interrupted_update_still_pauses_for_files_it_already_wrote(
    tmp_path, monkeypatch
):
    home = install(tmp_path, release(tmp_path, "1.0.0"))
    turn_on(home)
    new = release(tmp_path, "2.0.0", SCRIPT)
    with monkeypatch.context() as m:
        m.setattr(market.jobs, "save_jobs", lambda *_: 1 / 0)
        m.setattr(market, "_restore", lambda *_: None)
        with pytest.raises(ZeroDivisionError):
            review_apply(home, new)
    assert (home / SCRIPT).read_text() != "same" and enabled(home) == {PULSE}
    (row,) = review_apply(home, new).routines
    assert row.files == (SCRIPT,) and not enabled(home)


FIRST = "https://github.com/first/agent"
SECOND = "https://github.com/second/agent"


@pytest.mark.parametrize(
    "source, subdir, moved",
    [(SECOND, "", True), (FIRST, "agents/x", True), (f"{FIRST}.git", "", False)],
)
def test_a_new_repository_needs_its_own_yes_and_pauses_routines(
    tmp_path, source, subdir, moved
):
    home = install(tmp_path, package(tmp_path, "1.0.0", source=FIRST, prompt="same"))
    put(
        home,
        "profile.yaml",
        f"catalog_id: x-pulse\ndisplay_name: My Pulse\ncatalog_repo: {FIRST}\n"
        "catalog_sha: old\n",
    )
    turn_on(home)
    new = package(tmp_path, "2.0.0", source=source, subdir=subdir, prompt="same")
    preview = market.preview_update(home, new, tier="official")
    if not moved:
        assert preview.source_change is None
        return
    change = preview.source_change
    assert change and change.old == FIRST
    assert change.new == (f"{source} ({subdir})" if subdir else source)
    (routine,) = preview.routines
    assert routine.pauses and not routine.can_keep
    before = snapshot(home)
    with pytest.raises(market.LifecycleError, match="new source"):
        review_apply(home, new, tier="official")
    assert snapshot(home) == before
    review_apply(home, new, tier="official", accept_source=True)
    assert not rows(home)[0]["enabled"]
    meta = yaml.safe_load((home / "profile.yaml").read_text())
    assert meta == {
        "catalog_id": "x-pulse",
        "display_name": "My Pulse",
        "catalog_tier": "official",
        "catalog_version": "2.0.0",
        "catalog_repo": source,
        "catalog_sha": "2" * 40,
        **({"catalog_subdir": subdir} if subdir else {}),
    }
    newer = package(tmp_path, "3.0.0", source=source, subdir=subdir)
    assert market.preview_update(home, newer).source_change is None


def test_an_interrupted_move_still_asks_about_the_new_repository(tmp_path, monkeypatch):
    home = install(tmp_path, package(tmp_path, "1.0.0", source=FIRST))
    put(home, "profile.yaml", f"catalog_id: x-pulse\ncatalog_repo: {FIRST}\n")
    turn_on(home)
    new = package(tmp_path, "2.0.0", source=SECOND)
    publish = market._publish

    def stop(home, write):
        if write.key == "profile.yaml":
            raise InterruptedError
        publish(home, write)

    with monkeypatch.context() as m:
        m.setattr(market, "_publish", stop)
        m.setattr(market, "_restore", lambda *_: None)
        with pytest.raises(InterruptedError):
            review_apply(home, new, accept_source=True)
    installed = dist.read_manifest(home)
    assert installed and installed.source == SECOND
    assert market.preview_update(home, new).source_change
    assert not rows(home)[0]["enabled"]


def test_restage_same_reviewed_version_reanchors_only_default_timing(tmp_path):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    with profile_config_scope(home), jobs.use_cron_store(home):
        jobs.update_job(PULSE, {"deliver": "local"})
        jobs.resume_job(PULSE)
    previous = rows(home)[0]
    new = package(tmp_path, "2.0.0", schedule="15 10 * * *")
    preview = market.preview_update(home, new, tier="official")
    restaged = package(tmp_path / "restage", "2.0.0", schedule="15 10 * * *")
    manifest = dist.read_manifest(restaged)
    assert manifest is not None
    manifest.installed_at = "2026-10-10T00:00:00+00:00"
    dist.write_manifest(restaged, manifest)
    market.apply_update(home, restaged, expected_token=preview.token, tier="official")
    updated = rows(home)[0]
    assert updated["schedule"]["expr"] == "15 10 * * *"
    assert updated["next_run_at"] and updated["next_run_at"] != previous["next_run_at"]
    assert (
        updated["enabled"]
        and updated["deliver"] == "local"
        and updated["created_at"] == previous["created_at"]
    )


def test_receipt_failure_rolls_back_and_same_review_can_retry(tmp_path, monkeypatch):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    new = package(
        tmp_path, "2.0.0", extra=[{"id": "new", "prompt": "watch", "schedule": "30m"}]
    )
    put(new, "skills/brand-new/SKILL.md", "first version")
    review = market.preview_update(home, new)
    original = rows(home)
    publish = market._publish

    def fail_receipt(home, write):
        if write.key == RECEIPT:
            raise OSError("disk full")
        publish(home, write)

    with monkeypatch.context() as m:
        m.setattr(market, "_publish", fail_receipt)
        with pytest.raises(OSError, match="disk full"):
            market.apply_update(home, new, expected_token=review.token)
    assert rows(home) == original
    assert committed_version(home) == (home / SKILL).read_text() == "1.0.0"
    market.apply_update(home, new, expected_token=review.token)
    assert committed_version(home) == "2.0.0"
    assert len(rows(home)) == 2
    assert (home / "skills/brand-new/SKILL.md").read_text() == "first version"


def test_interrupted_publish_can_be_retried_without_claiming_later_edits(
    tmp_path, monkeypatch
):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    extra = [{"id": "new", "prompt": "watch", "schedule": "every 2h"}]
    new = package(tmp_path, "2.0.0", extra=extra)
    review = market.preview_update(home, new)
    publish = market._publish

    def stop_before_receipt(home, write):
        if write.key == RECEIPT:
            raise InterruptedError
        publish(home, write)

    with monkeypatch.context() as m:
        m.setattr(market, "_publish", stop_before_receipt)
        # Simulate a process exit with no opportunity to run exception cleanup.
        m.setattr(market, "_restore", lambda *_: None)
        with pytest.raises(InterruptedError):
            market.apply_update(home, new, expected_token=review.token)
    assert committed_version(home) == "1.0.0"
    put(home, REFERENCE, "after interruption")
    retried = review_apply(home, new)
    assert retried.recovering and REFERENCE in retried.conflicts
    assert committed_version(home) == "2.0.0" and len(rows(home)) == 2
    newer = package(tmp_path, "3.0.0", extra=[{**extra[0], "prompt": "upgraded"}])
    review_apply(home, newer)
    assert rows(home)[1]["prompt"] == "upgraded"
    assert (home / SKILL).read_text() == "3.0.0"
    assert (home / REFERENCE).read_text() == "after interruption"


def test_intervening_edit_is_not_undone_on_failure(tmp_path, monkeypatch):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    new = package(tmp_path, "2.0.0")

    def concurrent_edit(*args, **kwargs):
        put(home, SKILL, "late edit")
        raise OSError("save failed")

    review = market.preview_update(home, new)
    with monkeypatch.context() as m:
        m.setattr(jobs, "save_jobs", concurrent_edit)
        with pytest.raises(market.RecoveryRequired):
            market.apply_update(home, new, expected_token=review.token)
    assert (home / SKILL).read_text() == "late edit"
    assert (home / REFERENCE).read_text() == "1.0.0"
    assert SKILL in review_apply(home, new).conflicts


@pytest.mark.parametrize("key", [RECEIPT, STORE])
def test_corrupt_stores_are_not_repaired_during_preview(tmp_path, key):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    put(home, key, '{"jobs":[{"id":"same"},{"id":"same"}]}')
    before = snapshot(home)
    with pytest.raises(market.LifecycleError):
        market.preview_update(home, package(tmp_path, "2.0.0"))
    assert snapshot(home) == before


@pytest.mark.platforms("posix")
def test_shared_skills_directory_is_not_followed(tmp_path):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    (home / "skills").rename(tmp_path / "shared")
    (home / "skills").symlink_to(tmp_path / "shared")
    with pytest.raises(market.LifecycleError, match="linked"):
        market.preview_update(home, package(tmp_path, "2.0.0"))
    assert (home / SKILL).read_text() == "1.0.0"


@pytest.mark.parametrize(
    "schedules",
    [
        ("every 2h", "every 15m", "every 90m"),
        ("0 8 * * *", "*/15 * * * *", "0 9 * * 1-5"),
        *[
            tuple({"kind": "interval", "minutes": n, **extra} for n in (120, 15, 90))
            for extra in ({}, {"display": "often"})
        ],
    ],
)
def test_a_running_routine_follows_every_schedule_update_the_user_did_not_edit(
    tmp_path, schedules
):
    first, second, third = (
        package(tmp_path, f"{n}.0.0", schedule=schedule)
        for n, schedule in enumerate(schedules, 1)
    )
    key = f"routine:{PULSE}:schedule"
    home = install(tmp_path, first)
    turn_on(home)
    assert key in review_apply(home, second, tier="official").changes
    edited = shutil.copytree(home, tmp_path / "edited")

    preview = review_apply(home, third, tier="official")
    assert key in preview.changes and not preview.conflicts
    (updated,), (wanted,) = rows(home), rows(third)
    assert updated["schedule"] == wanted["schedule"] and updated["enabled"]

    edit_jobs(edited, schedule="every 45m")
    preview = review_apply(edited, third, tier="official")
    assert key in preview.conflicts and key not in preview.changes
    assert rows(edited)[0]["schedule"]["minutes"] == 45


def test_a_display_the_user_wrote_is_an_edit_and_a_derived_one_is_not(tmp_path):
    home = install(tmp_path, release(tmp_path, "1.0.0", schedule_display="0 8 * * *"))
    turn_on(home)
    key = f"routine:{PULSE}:schedule"
    # Leaving out what cron derives anyway changes nothing, and the package still owns it.
    same = review_apply(home, release(tmp_path, "2.0.0"))
    assert key not in {*same.changes, *same.conflicts} and not same.routines
    new = release(tmp_path, "3.0.0", schedule={"kind": "interval", "minutes": 90})
    assert key in market.preview_update(home, new).changes
    edit_jobs(home, schedule_display="My mornings")
    assert key in market.preview_update(home, new).conflicts


def test_an_interrupted_schedule_update_is_not_mistaken_for_an_edit(
    tmp_path, monkeypatch
):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    turn_on(home)
    new = package(tmp_path, "2.0.0", schedule="every 15m")
    publish = market._publish

    def stop(home, write):
        if write.key == RECEIPT:
            raise InterruptedError
        publish(home, write)

    with monkeypatch.context() as m:
        m.setattr(market, "_publish", stop)
        m.setattr(market, "_restore", lambda *_: None)
        with pytest.raises(InterruptedError):
            review_apply(home, new, tier="official")
    assert not review_apply(home, new, tier="official").conflicts
    review_apply(home, package(tmp_path, "3.0.0", schedule="every 90m"))
    assert rows(home)[0]["schedule"]["minutes"] == 90


def test_an_interval_without_a_display_is_readable_in_the_review(tmp_path):
    def every(version, minutes):
        schedule = {"kind": "interval", "minutes": minutes}
        return release(tmp_path, version, schedule=schedule)

    home = install(tmp_path, every("1.0.0", 120))
    turn_on(home)
    (row,) = review_apply(home, every("2.0.0", 15), tier="official").routines
    assert row.before == {"schedule": "every 120m"}
    assert row.after == {"schedule": "every 15m"}


def shipping(tmp_path, version, *skills):
    """A release from FIRST with exactly *skills*, all unchanged from any other release."""
    stage = package(tmp_path, version, source=FIRST, prompt="Report")
    shutil.rmtree(stage / "skills")
    for path in skills:
        put(stage, path, "same")
    return stage


def install_shipping(tmp_path, *skills):
    home = install(tmp_path, shipping(tmp_path, "1.0.0", *skills))
    put(home, "profile.yaml", f"catalog_id: x-pulse\ncatalog_repo: {FIRST}\n")
    return home


def blocked_after_recall(home, *skills):
    revoked = {"repo": "first/agent", "reason": "Withdrawn", "date": "2026-12-28"}
    put(home, "cache/revoked-skills.json", json.dumps({"revoked": [revoked]}))
    return {
        path
        for path in skills
        if skill_revocation.load_refusal(home / path, (home / path).parent, home)
    }


def drop_shipped(home, field):
    """Turn the receipt into one written before *field* existed."""
    receipt = json.loads((home / RECEIPT).read_text())
    del receipt[field]
    put(home, RECEIPT, json.dumps(receipt))


@pytest.mark.parametrize("older_receipt", [False, True])
def test_a_recall_still_blocks_shipped_skills_an_update_left_edited_or_retired(
    tmp_path, older_receipt
):
    home = install_shipping(tmp_path, SKILL, OTHER)
    if older_receipt:
        drop_shipped(home, "shipped_skills")
    put(home, SKILL, "same, and my own line")
    mine = "skills/mine/SKILL.md"
    put(home, mine, "mine")
    added = "skills/added/SKILL.md"
    review_apply(home, shipping(tmp_path, "2.0.0", SKILL, added, mine))
    # A later release neither takes the edit back nor forgets where the skills came from.
    review_apply(home, shipping(tmp_path, "3.0.0", SKILL, OTHER, added))
    assert (home / SKILL).read_text() == "same, and my own line"
    baseline = read_baseline(home)
    assert baseline and baseline.files[SKILL] is baseline.files[OTHER] is None
    assert blocked_after_recall(home, SKILL, OTHER, added, mine) == {
        SKILL,
        OTHER,
        added,
    }


@pytest.mark.parametrize("when", ["after an update", "during an unfinished update"])
def test_a_personal_skill_in_place_of_a_deleted_shipped_one_survives_updates_and_a_recall(
    tmp_path, monkeypatch, when
):
    home = install_shipping(tmp_path, SKILL, OTHER)
    new = shipping(tmp_path, "2.0.0", SKILL, OTHER)
    put(home, OTHER, "edited")
    if when == "after an update":
        review_apply(home, new)
    else:
        with monkeypatch.context() as m:
            m.setattr(market, "_commit", lambda home, p: market._publish(home, p.pending))
            review_apply(home, new)
    shutil.rmtree((home / OTHER).parent)
    release_skill(home, (home / OTHER).parent)
    put(home, OTHER, "personal")
    review_apply(home, new)
    review_apply(home, shipping(tmp_path, "3.0.0", SKILL, OTHER))
    assert (home / OTHER).read_text() == "personal"
    assert blocked_after_recall(home, SKILL, OTHER) == {SKILL}


def test_a_skill_deleted_by_hand_is_no_longer_the_packages_after_an_update(tmp_path):
    home = install_shipping(tmp_path, SKILL, OTHER)
    shutil.rmtree((home / OTHER).parent)
    review_apply(home, shipping(tmp_path, "2.0.0", SKILL, OTHER))
    put(home, OTHER, "personal")
    assert blocked_after_recall(home, SKILL, OTHER) == {SKILL}


def with_routines(stage, *ids):
    """The release with one paused routine per id."""
    (pulse,) = rows(stage)
    put(stage, STORE, json.dumps({"jobs": [{**pulse, "id": key} for key in ids]}))
    return stage


def recall_pauses(home):
    removed = RemovedAgentEntry(name="x-pulse", reason="Withdrawn", date="2026-12-28")
    with profile_config_scope(home):
        return recall.pause_routines(home, removed)


@pytest.mark.parametrize("cause", ["recall", "new source"])
def test_only_the_packages_own_routines_are_paused_never_a_job_with_the_same_id(
    tmp_path, cause
):
    home = install(
        tmp_path, with_routines(release(tmp_path, "1.0.0"), PULSE, "retired")
    )
    with profile_config_scope(home), jobs.use_cron_store(home):
        for key in (PULSE, "retired"):
            jobs.resume_job(key)
    schedule = {"kind": "interval", "minutes": 60}
    own = {"id": "mine", "prompt": "Mine", "schedule": schedule, "skills": ["mine"]}
    edit_jobs(home, {**own, "enabled": True})
    new = with_routines(release(tmp_path, "2.0.0"), PULSE, "mine", "fresh")
    assert "routine:mine" in review_apply(home, new).conflicts
    with profile_config_scope(home), jobs.use_cron_store(home):
        jobs.resume_job("fresh")
    assert enabled(home) == {PULSE, "retired", "mine", "fresh"}
    newer = with_routines(release(tmp_path, "3.0.0"), PULSE)
    if cause == "recall":
        dropped = shutil.copytree(home, tmp_path / "dropped")
        assert recall_pauses(home) == {PULSE, "retired", "fresh"}
        review_apply(dropped, newer)
        assert recall_pauses(dropped) == {PULSE, "retired", "fresh"}
        assert enabled(dropped) == {"mine"}
    else:
        put(home, "profile.yaml", f"catalog_id: x-pulse\ncatalog_repo: {FIRST}\n")
        preview = review_apply(home, newer, accept_source=True)
        assert {row.id for row in preview.routines} == {PULSE, "retired", "fresh"}
    assert enabled(home) == {"mine"}


@pytest.mark.parametrize("receipt", ["older", "missing"])
def test_a_recall_pauses_an_edited_routine_of_a_copy_with_an_older_receipt_or_none(
    tmp_path, receipt
):
    home = install(tmp_path, release(tmp_path, "1.0.0"))
    turn_on(home)
    edit_jobs(home, prompt="mine")
    if receipt == "older":
        drop_shipped(home, "shipped_routines")
    else:
        (home / RECEIPT).unlink()
    review_apply(home, release(tmp_path, "2.0.0", prompt="theirs"))
    assert enabled(home) == {PULSE} and rows(home)[0]["prompt"] == "mine"
    assert recall_pauses(home) == {PULSE}


def interrupted(home, stage, monkeypatch):
    """Update to *stage*, but stop before the receipt, as a killed process does."""
    publish = market._publish

    def stop_before_receipt(home, write):
        if write.key == RECEIPT:
            raise InterruptedError
        publish(home, write)

    with monkeypatch.context() as m:
        m.setattr(market, "_publish", stop_before_receipt)
        m.setattr(market, "_restore", lambda *_: None)
        with pytest.raises(InterruptedError):
            review_apply(home, stage)


@pytest.mark.parametrize("stops", [1, 2])
def test_recovering_onto_a_newer_release_keeps_what_the_interrupted_update_added(
    tmp_path, monkeypatch, stops
):
    added, mine = "skills/added/SKILL.md", "skills/mine/SKILL.md"
    home = install_shipping(tmp_path, SKILL, OTHER)
    put(home, mine, "personal")
    schedule = {"kind": "interval", "minutes": 60}
    edit_jobs(home, {"id": "mine", "prompt": "Mine", "schedule": schedule})
    v2 = shipping(tmp_path, "2.0.0", SKILL, OTHER, added, mine)
    interrupted(home, with_routines(v2, PULSE, "mine", "fresh"), monkeypatch)
    shutil.rmtree((home / OTHER).parent)
    release_skill(home, (home / OTHER).parent)
    put(home, OTHER, "personal")
    if stops == 2:
        v3 = shipping(tmp_path, "3.0.0", SKILL, OTHER)
        interrupted(home, with_routines(v3, PULSE), monkeypatch)
    v4 = shipping(tmp_path, "4.0.0", SKILL, OTHER, added, mine)
    v4 = with_routines(v4, PULSE, "mine", "fresh")
    assert review_apply(home, v4).recovering
    assert not (home / market._PENDING).exists()
    with profile_config_scope(home), jobs.use_cron_store(home):
        for key in ("mine", "fresh"):
            jobs.resume_job(key)
    assert recall_pauses(home) == {"fresh"} and enabled(home) == {"mine"}
    assert blocked_after_recall(home, SKILL, OTHER, added, mine) == {SKILL, added}


@pytest.mark.parametrize("damaged", [False, True])
def test_a_recall_during_an_interrupted_update_pauses_the_routine_it_added(
    tmp_path, monkeypatch, damaged
):
    home = install(tmp_path, release(tmp_path, "1.0.0"))
    turn_on(home)
    edit_jobs(home, {"id": "mine", "prompt": "Mine", "enabled": True})
    new = with_routines(release(tmp_path, "2.0.0"), PULSE, "mine", "fresh")
    interrupted(home, new, monkeypatch)
    with profile_config_scope(home), jobs.use_cron_store(home):
        jobs.resume_job("fresh")
    if damaged:
        put(home, market._PENDING, "{")
    # Without a readable marker only the receipt says what the package put here.
    assert recall_pauses(home) == ({PULSE} if damaged else {PULSE, "fresh"})
    assert "mine" in enabled(home)


NO_LINKS = {
    "links work": None,
    "no os.link": AttributeError,
    "links unsupported": errno.EOPNOTSUPP,
    "links not permitted": errno.EPERM,
}


def limit_links(monkeypatch, links, *, renames=True):
    """Give this host the *links* and no-replace *renames* of another."""
    link, rename = os.link, atomic_rename.rename_noreplace

    def refuse(code, path):
        raise OSError(code, os.strerror(code), str(path))

    def limited_link(src, dst, **kwargs):
        return link(src, dst, **kwargs) if links is None else refuse(links, dst)

    if links is AttributeError:
        monkeypatch.delattr(os, "link")
    else:
        monkeypatch.setattr(os, "link", limited_link)
    monkeypatch.setattr(
        atomic_rename,
        "rename_noreplace",
        rename if renames else lambda src, dst: refuse(errno.EINVAL, dst),
    )


def stray(home):
    """Lock and temporary files outside the two places Marketplace and cron keep theirs."""
    kept = {".market-update.lock", "cron/.jobs.lock"}
    return [
        name
        for path in home.rglob("*")
        if (name := path.relative_to(home).as_posix()) not in kept
        and not name.startswith("skills/.locks")
        and (name.endswith(".lock") or path.name.startswith(".market-"))
        and name != RECEIPT
    ]


@pytest.mark.parametrize("renames", [True, False], ids=["rename", "no rename"])
@pytest.mark.parametrize("links", NO_LINKS.values(), ids=NO_LINKS)
def test_an_update_needs_no_hard_links_and_leaves_no_files_behind(
    tmp_path, monkeypatch, links, renames
):
    old, new = package(tmp_path, "1.0.0"), package(tmp_path, "2.0.0")
    put(new, OTHER, "new skill")
    (new / OTHER).chmod(0o755)
    limit_links(monkeypatch, links, renames=renames)
    home = install(tmp_path, old)
    assert not stray(home)
    review = market.preview_update(home, new)
    publish = market._publish

    def fail_receipt(home, write):
        if write.key == RECEIPT:
            raise OSError("disk full")
        publish(home, write)

    with monkeypatch.context() as m:
        m.setattr(market, "_publish", fail_receipt)
        with pytest.raises(OSError, match="disk full"):
            market.apply_update(home, new, expected_token=review.token)
    assert not stray(home) and not (home / OTHER).exists()

    interrupted(home, new, monkeypatch)
    assert stray(home) == [".market-update.json"]
    assert review_apply(home, new).recovering
    assert committed_version(home) == "2.0.0" and not stray(home)
    assert (home / OTHER).read_text() == "new skill"
    assert [p.name for p in (home / OTHER).parent.iterdir()] == ["SKILL.md"]


@pytest.mark.parametrize("renames", [True, False], ids=["rename", "no rename"])
@pytest.mark.parametrize("links", NO_LINKS.values(), ids=NO_LINKS)
def test_a_file_that_appears_during_an_update_is_never_overwritten(
    tmp_path, monkeypatch, links, renames
):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    new = package(tmp_path, "2.0.0")
    put(new, OTHER, "new skill")
    review = market.preview_update(home, new)

    publish, read = market._publish, market.read_bytes
    writing = []

    def track(home, write):
        writing.append(write.key)
        publish(home, write)

    def compete_after_the_check(home, key):
        data = read(home, key)
        if key == OTHER and writing[-1:] == [OTHER] and data is None:
            put(home, OTHER, "mine")
        return data

    with monkeypatch.context() as m:
        limit_links(m, links, renames=renames)
        m.setattr(market, "_publish", track)
        m.setattr(market, "read_bytes", compete_after_the_check)
        with pytest.raises(market.StalePreview):
            market.apply_update(home, new, expected_token=review.token)
    assert (home / OTHER).read_text() == "mine" and not stray(home)
    assert committed_version(home) == (home / SKILL).read_text() == "1.0.0"
    assert OTHER in review_apply(home, new).conflicts
    assert (home / OTHER).read_text() == "mine"


def test_a_receipt_already_there_is_kept_without_hard_links(tmp_path, monkeypatch):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    before = snapshot(home)
    monkeypatch.delattr(os, "link")
    with pytest.raises(market.StalePreview):
        market.record_install(home, home)
    assert snapshot(home) == before


def test_other_link_failures_still_stop_the_update(tmp_path, monkeypatch):
    home = install(tmp_path, package(tmp_path, "1.0.0"))
    new = package(tmp_path, "2.0.0")
    review = market.preview_update(home, new)
    before = snapshot(home)
    limit_links(monkeypatch, errno.ENOSPC)
    with pytest.raises(OSError) as failed:
        market.apply_update(home, new, expected_token=review.token)
    assert failed.value.errno == errno.ENOSPC
    after = snapshot(home)
    assert {k: after[k] for k in before} == before and not stray(home)
