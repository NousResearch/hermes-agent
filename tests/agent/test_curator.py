"""Tests for agent/curator.py — orchestrator, idle gating, state transitions.

LLM spawning is never exercised here — `_run_llm_review` is monkeypatched so
tests run fully offline and the curator module doesn't need real credentials.
"""

from __future__ import annotations

import importlib
import json
import threading
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path

import pytest


@pytest.fixture
def curator_env(tmp_path, monkeypatch):
    """Isolated HERMES_HOME + freshly reloaded curator + skill_usage modules."""
    home = tmp_path / ".hermes"
    (home / "skills").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    import tools.skill_usage as usage
    importlib.reload(usage)
    from agent import curator
    importlib.reload(curator)

    # Neutralize the real LLM pass by default — tests opt in per-case.
    monkeypatch.setattr(curator, "_run_llm_review", lambda prompt: "llm-stub")

    # Default: no config file → curator defaults. Tests can override.
    monkeypatch.setattr(curator, "_load_config", dict)
    # Pin prune_builtins OFF by default so transition tests don't pick up
    # built-ins unless they explicitly enable it. Both config-reading paths
    # are pinned (curator reads via _load_config; skill_usage reads config
    # directly). Tests opt in with _enable_prune_builtins(...).
    monkeypatch.setattr(usage, "_prune_builtins_enabled", lambda: False)

    yield {"home": home, "curator": curator, "usage": usage}

    # Teardown: a curator review launched with synchronous=False spawns a
    # daemon "curator-review" thread that calls save_state() when it finishes.
    # save_state() resolves the state path from HERMES_HOME at write time, so a
    # straggler thread that outlives this test would write into whatever home
    # the *next* test has configured (or the default ~/.hermes once monkeypatch
    # restores the env) — corrupting an unrelated test's state file. This race
    # is invisible on a fast machine but flakes under CI load. Join any such
    # thread here, while HERMES_HOME is still pinned to this test's tmp home
    # (curator_env depends on monkeypatch, so this teardown runs before the
    # monkeypatch env is restored). See the salvage of #14261 CI flake.
    for t in threading.enumerate():
        if t.name == "curator-review" and t.is_alive():
            t.join(timeout=10.0)


def _write_skill(skills_dir: Path, name: str):
    d = skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: x\n---\n", encoding="utf-8",
    )
    return d


# ---------------------------------------------------------------------------
# Config gates
# ---------------------------------------------------------------------------






def test_bundled_skills_are_off_limits_unless_opted_in(curator_env, monkeypatch):
    """Shipped skills vanishing after 30 idle days is opt-in: with no config the reader says off, and
    the same reader flips with the key. Both loaders see the same answer (DEFAULT_CONFIG agrees)."""
    import importlib
    import tools.skill_usage as usage
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    importlib.reload(usage)  # the fixture pins _prune_builtins_enabled; reload restores the real reader
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"curator": {}})
    assert usage._prune_builtins_enabled() is False
    assert DEFAULT_CONFIG["curator"]["prune_builtins"] is False
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"curator": {"prune_builtins": True}})
    assert usage._prune_builtins_enabled() is True





# ---------------------------------------------------------------------------
# should_run_now
# ---------------------------------------------------------------------------

def test_first_run_defers(curator_env):
    """The FIRST observation of the curator (fresh install, no state file)
    must NOT trigger an immediate run. The curator is designed to run after
    a full ``interval_hours`` of skill activity, not on the first background
    tick after installation. Fixes #18373.
    """
    c = curator_env["curator"]
    # No state file — should defer and seed last_run_at.
    assert c.should_run_now() is False
    state = c.load_state()
    assert state.get("last_run_at") is not None, (
        "first observation should seed last_run_at so the interval clock "
        "starts ticking instead of firing immediately next tick"
    )
    # A second immediate call still returns False (seeded, not yet stale).
    assert c.should_run_now() is False








def test_set_paused_roundtrip(curator_env):
    c = curator_env["curator"]
    c.set_paused(True)
    assert c.is_paused() is True
    c.set_paused(False)
    assert c.is_paused() is False


# ---------------------------------------------------------------------------
# Automatic state transitions
# ---------------------------------------------------------------------------





@pytest.mark.parametrize("bad_days", [0, -5])
def test_non_positive_archive_after_days_falls_back_to_default(curator_env, monkeypatch, bad_days):
    """``curator.archive_after_days: 0`` (or negative) collapses archive_cutoff onto or past "now",
    which would mass-archive every skill with any past activity on the very next automatic pass.
    ``hermes curator prune --days`` already refuses the same value; apply_automatic_transitions()
    runs unconfirmed on an idle tick, so it must fall back to the default instead."""
    c = curator_env["curator"]
    u = curator_env["usage"]
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "just-used")
    _backdate(u, "just-used", 0)
    monkeypatch.setattr(c, "_load_config", lambda: {"archive_after_days": bad_days})

    counts = c.apply_automatic_transitions()

    assert counts["archived"] == 0
    assert u.load_usage()["just-used"]["state"] == u.STATE_ACTIVE
    assert c.get_archive_after_days() == c.DEFAULT_ARCHIVE_AFTER_DAYS


@pytest.mark.parametrize("bad_days", [0, -5])
def test_non_positive_stale_after_days_falls_back_to_default(curator_env, monkeypatch, bad_days):
    """Same bound for ``stale_after_days`` — a non-positive value must not zero out the
    use_count==0 grace floor apply_automatic_transitions() relies on."""
    c = curator_env["curator"]
    monkeypatch.setattr(c, "_load_config", lambda: {"stale_after_days": bad_days})
    assert c.get_stale_after_days() == c.DEFAULT_STALE_AFTER_DAYS


@pytest.mark.parametrize("bad_hours", [0, -3])
def test_non_positive_interval_hours_falls_back_to_default(curator_env, monkeypatch, bad_hours):
    """``curator.interval_hours: 0`` (or negative) made should_run_now() true on every idle tick,
    re-running the review pass each time; it must fall back to the default interval instead."""
    c = curator_env["curator"]
    monkeypatch.setattr(c, "_load_config", lambda: {"interval_hours": bad_hours})
    now = datetime.now(UTC)
    c.save_state({"last_run_at": (now - timedelta(minutes=1)).isoformat()})

    assert c.get_interval_hours() == c.DEFAULT_INTERVAL_HOURS
    assert c.should_run_now(now=now) is False


def test_bad_bounded_value_warns_once_per_distinct_value(curator_env, monkeypatch, caplog):
    """The dashboard status endpoint polls these getters, so a bad value logs once, not per poll;
    a different bad value (the user edited config again) logs again."""
    c = curator_env["curator"]
    cfg = {"archive_after_days": 0}
    monkeypatch.setattr(c, "_load_config", lambda: cfg)
    with caplog.at_level("WARNING", logger=c.logger.name):
        for _ in range(3):
            c.get_archive_after_days()
        cfg["archive_after_days"] = -1
        c.get_archive_after_days()
        c.get_archive_after_days()
    msgs = [r.getMessage() for r in caplog.records if "archive_after_days" in r.getMessage()]
    assert len(msgs) == 2, msgs
    assert "got 0" in msgs[0] and "got -1" in msgs[1]


def test_pinned_skill_is_never_touched(curator_env):
    c = curator_env["curator"]
    u = curator_env["usage"]
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "precious")

    super_old = (datetime.now(UTC) - timedelta(days=365)).isoformat()
    data = u.load_usage()
    data["precious"] = u._empty_record()
    data["precious"]["created_by"] = "agent"
    data["precious"]["last_used_at"] = super_old
    data["precious"]["created_at"] = super_old
    data["precious"]["pinned"] = True
    u.save_usage(data)

    counts = c.apply_automatic_transitions()
    assert counts["archived"] == 0
    assert counts["marked_stale"] == 0
    rec = u.get_record("precious")
    assert rec["state"] == "active"  # untouched
    assert rec["pinned"] is True






def _backdate(u, name: str, days: int, *, use_count: int = 1):
    """Write an agent-created usage record whose activity is *days* old."""
    ts = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    data = u.load_usage()
    data[name] = u._empty_record()
    data[name]["created_by"] = "agent"
    data[name]["created_at"] = ts
    data[name]["last_used_at"] = ts if use_count else None
    data[name]["last_activity_at"] = ts if use_count else None
    data[name]["use_count"] = use_count
    u.save_usage(data)










def _write_cron_job(home: Path, skill_ref: str, monkeypatch):
    """Write a real jobs.json referencing *skill_ref* and reload ``cron.jobs``.

    Deliberately does NOT stub ``_cron_referenced_skills`` — these cases
    exercise the real protection lookup end to end. ``SKILLS_DIR`` is pinned
    because the path resolver reads it at call time to decide which roots are
    trusted (the same attribute the repo's other skill tests patch).
    """
    import importlib
    import json

    from tools import skills_tool
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", home / "skills")

    cron_dir = home / "cron"
    cron_dir.mkdir(parents=True, exist_ok=True)
    (cron_dir / "jobs.json").write_text(
        json.dumps([{
            "id": "job1",
            "name": "quarterly digest",
            "enabled": True,
            "prompt": "write the digest",
            "skills": [skill_ref],
            "schedule": {"kind": "cron", "expr": "0 9 1 */3 *"},
        }]),
        encoding="utf-8",
    )
    import cron.jobs as cron_jobs
    importlib.reload(cron_jobs)
    return cron_jobs


def test_cron_referenced_skill_by_name_survives_inactivity(curator_env, monkeypatch):
    """Control: the plain-name reference form has always been protected."""
    c = curator_env["curator"]
    u = curator_env["usage"]
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "quarterly-report")
    _backdate(u, "quarterly-report", 200)
    _write_cron_job(curator_env["home"], "quarterly-report", monkeypatch)

    counts = c.apply_automatic_transitions()

    assert counts["archived"] == 0
    assert u.load_usage()["quarterly-report"]["state"] == u.STATE_ACTIVE


def test_unresolvable_reference_is_kept_verbatim(curator_env, tmp_path, monkeypatch):
    """A path outside the skills roots can't be canonicalized; keep it rather
    than dropping the name (the resolver passes such values through)."""
    outside = tmp_path / "elsewhere" / "some-skill"
    cron_jobs = _write_cron_job(curator_env["home"], str(outside), monkeypatch)

    assert cron_jobs.referenced_skill_names() == {
        str(outside).strip().lstrip("/")
    }


def test_unreferenced_skill_is_still_archived(curator_env, monkeypatch):
    """Guard against over-protecting: a skill no job mentions still ages out."""
    c = curator_env["curator"]
    u = curator_env["usage"]
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "quarterly-report")
    _write_skill(skills_dir, "orphan")
    _backdate(u, "quarterly-report", 200)
    _backdate(u, "orphan", 200)
    _write_cron_job(curator_env["home"], str(skills_dir / "quarterly-report"), monkeypatch)

    c.apply_automatic_transitions()

    usage = u.load_usage()
    assert usage["quarterly-report"]["state"] == u.STATE_ACTIVE
    assert usage["orphan"]["state"] == u.STATE_ARCHIVED






# ---------------------------------------------------------------------------
# prune_builtins: curator may archive bundled built-ins after inactivity
# ---------------------------------------------------------------------------

def _enable_prune_builtins(curator_env, monkeypatch):
    """Flip curator.prune_builtins on (skill_usage is the only reader now)."""
    u = curator_env["usage"]
    monkeypatch.setattr(u, "_prune_builtins_enabled", lambda: True)


def _disable_prune_builtins(curator_env, monkeypatch):
    """Flip curator.prune_builtins off (skill_usage is the only reader now)."""
    u = curator_env["usage"]
    monkeypatch.setattr(u, "_prune_builtins_enabled", lambda: False)


def _write_bundled_and_agent(curator_env, u):
    """One bundled built-in, one ``skills.disabled`` agent skill and one plain agent-created skill under the test home."""
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "bundled-fixture")
    _write_skill(skills_dir, "disabled-fixture")
    _write_skill(skills_dir, "agent-fixture")
    (skills_dir / ".bundled_manifest").write_text(
        "bundled-fixture:deadbeef\n", encoding="utf-8",
    )
    (curator_env["home"] / "config.yaml").write_text(
        "skills:\n  disabled:\n    - disabled-fixture\n", encoding="utf-8",
    )
    u.mark_agent_created("disabled-fixture")
    u.mark_agent_created("agent-fixture")
    return skills_dir


def test_llm_candidate_list_omits_bundled_and_disabled_skills(
    curator_env, monkeypatch,
):
    """The LLM pass is only offered candidates it can act on (#111608, #113013).

    Bundled skills: ``prune_builtins`` makes them archive-eligible for the
    deterministic walk, but every background ``skill_manage`` write to one is
    refused. Disabled skills: ``skill_view`` — the fork's only read path —
    refuses them. Either way the fork loops on refusals until the
    same-tool-failure halt ends the run with zero findings. The aging pass
    (``list_agent_created_skill_names``) must still see both.
    """
    c = curator_env["curator"]
    u = curator_env["usage"]
    _write_bundled_and_agent(curator_env, u)
    _enable_prune_builtins(curator_env, monkeypatch)

    aging = set(u.list_agent_created_skill_names())
    assert {"bundled-fixture", "disabled-fixture", "agent-fixture"} <= aging

    listing = c._render_candidate_list()
    assert "agent-fixture" in listing
    assert "bundled-fixture" not in listing
    assert "disabled-fixture" not in listing


def test_llm_prompt_does_not_invite_bundled_writes_when_prune_builtins_on(
    curator_env, monkeypatch,
):
    """The delivered review prompt must not override hard rule #1.

    ``PRUNE-BUILTINS MODE IS ON`` used to tell the model bundled skills were
    in the candidate list and may be archived by the LLM. Archival is the
    deterministic pass's job; the LLM pass must not be asked to mutate them.
    When nothing actionable remains the fork is skipped outright.
    """
    c = curator_env["curator"]
    u = curator_env["usage"]
    skills_dir = _write_bundled_and_agent(curator_env, u)
    _enable_prune_builtins(curator_env, monkeypatch)

    captured = {}

    def _stub(prompt):
        captured["prompt"] = prompt
        return {"final": "", "summary": "s", "model": "", "provider": "",
                "tool_calls": [], "error": None}

    monkeypatch.setattr(c, "_run_llm_review", _stub)
    c.run_curator_review(synchronous=True, consolidate=True, dry_run=True)

    prompt = captured["prompt"]
    assert "agent-fixture" in prompt
    assert "bundled-fixture" not in prompt
    assert "disabled-fixture" not in prompt

    # Only bundled + disabled candidates left: no fork at all.
    import shutil
    shutil.rmtree(skills_dir / "agent-fixture")
    captured.clear()
    c.run_curator_review(synchronous=True, consolidate=True, dry_run=True)
    assert "prompt" not in captured


def test_prune_builtins_still_archives_bundled_via_deterministic_pass(
    curator_env, monkeypatch,
):
    """Flag on: a long-idle bundled skill is archived without the LLM list."""
    c = curator_env["curator"]
    u = curator_env["usage"]
    skills_dir = _write_bundled_and_agent(curator_env, u)
    _enable_prune_builtins(curator_env, monkeypatch)

    super_old = (datetime.now(UTC) - timedelta(days=200)).isoformat()
    data = u.load_usage()
    data["bundled-fixture"] = u._empty_record()
    data["bundled-fixture"]["last_used_at"] = super_old
    data["bundled-fixture"]["created_at"] = super_old
    data["bundled-fixture"]["use_count"] = 1
    u.save_usage(data)

    # Eligible for the deterministic walk...
    names = set(u.list_agent_created_skill_names())
    assert "bundled-fixture" in names
    # ...but not for the LLM rewrite pass.
    assert "bundled-fixture" not in c._render_candidate_list()

    counts = c.apply_automatic_transitions()
    assert counts["archived"] >= 1
    assert not (skills_dir / "bundled-fixture").exists()
    assert "bundled-fixture" in u.read_suppressed_names()












def test_protected_builtin_never_archived_even_when_stale(curator_env, monkeypatch):
    """A protected built-in is never archived, even when it is a stale
    bundled skill under prune_builtins — it backs a load-bearing UX path and
    must survive every curator pass.

    The shipped set is currently empty (``plan`` graduated to a built-in
    command), so the mechanism is exercised with a sentinel name."""
    u = curator_env["usage"]
    c = curator_env["curator"]
    skills_dir = curator_env["home"] / "skills"
    name = "sentinel-protected-skill"
    monkeypatch.setattr(u, "PROTECTED_BUILTIN_SKILLS", {name})
    _write_skill(skills_dir, name)
    (skills_dir / ".bundled_manifest").write_text(f"{name}:abc\n", encoding="utf-8")
    _enable_prune_builtins(curator_env, monkeypatch)

    # Force a record that is far past the archive cutoff.
    super_old = (datetime.now(UTC) - timedelta(days=500)).isoformat()
    data = u.load_usage()
    data[name] = u._empty_record()
    data[name]["last_used_at"] = super_old
    u.save_usage(data)

    counts = c.apply_automatic_transitions()
    assert counts["archived"] == 0
    # Not even enumerated as a candidate → not "checked".
    assert name not in u.list_agent_created_skill_names()
    assert (skills_dir / name).exists()
    assert name not in u.read_suppressed_names()




def test_preseeded_never_used_builtin_is_reanchored_not_staled(curator_env, monkeypatch):
    """Telemetry records a bundled skill the moment it is seeded, months before the curator's first
    sight; anchoring on that created_at marked 71 built-ins stale on one first run (#79295). First
    sight re-anchors the clock (and reactivates a record the bug already staled); the skill then
    ages normally and still goes stale after a full window of non-use."""
    u, c = curator_env["usage"], curator_env["curator"]
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "bundled-helper")
    (skills_dir / ".bundled_manifest").write_text("bundled-helper:abc\n", encoding="utf-8")
    _enable_prune_builtins(curator_env, monkeypatch)
    super_old = (datetime.now(UTC) - timedelta(days=365)).isoformat()
    data = u.load_usage()
    data["bundled-helper"] = {**u._empty_record(), "created_at": super_old, "state": u.STATE_STALE}
    u.save_usage(data)

    t0 = datetime.now(UTC)
    counts = c.apply_automatic_transitions(now=t0)
    assert (counts["marked_stale"], counts["archived"], counts["seeded"]) == (0, 0, 1)
    rec = u.get_record("bundled-helper")
    assert rec["state"] == "active" and rec["first_seen_at"] is not None
    assert datetime.fromisoformat(rec["created_at"]) > datetime.fromisoformat(super_old)

    # One-shot: 15 days of continued non-use (past stale_after_days=14) → stale, not deferred forever.
    counts = c.apply_automatic_transitions(now=t0 + timedelta(days=15))
    assert counts["marked_stale"] == 1 and u.get_record("bundled-helper")["state"] == "stale"


def test_prune_builtins_never_touches_hub_skills(curator_env, monkeypatch):
    u = curator_env["usage"]
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "hubskill")
    hub_dir = skills_dir / ".hub"
    hub_dir.mkdir(parents=True, exist_ok=True)
    (hub_dir / "lock.json").write_text(
        '{"version": 1, "installed": {"hubskill": {"install_path": "hubskill"}}}',
        encoding="utf-8",
    )
    _enable_prune_builtins(curator_env, monkeypatch)

    # Even with prune_builtins on, hub-installed skills stay off-limits.
    assert u.is_curation_eligible("hubskill") is False
    ok, _msg = u.archive_skill("hubskill")
    assert ok is False
    assert (skills_dir / "hubskill").exists()


# ---------------------------------------------------------------------------
# run_curator_review orchestration
# ---------------------------------------------------------------------------

def test_run_review_records_state(curator_env):
    c = curator_env["curator"]
    u = curator_env["usage"]
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "a")
    u.mark_agent_created("a")

    result = c.run_curator_review(synchronous=True)
    assert "started_at" in result
    state = c.load_state()
    assert state["last_run_at"] is not None
    assert state["run_count"] >= 1
    assert state["last_run_summary"] is not None




def test_dry_run_injects_report_only_banner(curator_env, monkeypatch):
    """The dry-run prompt must carry a banner instructing the LLM not to
    call any mutating tool. This is defense in depth — the caller also
    skips automatic transitions — but the LLM prompt is the only guard
    against the model calling skill_manage directly."""
    c = curator_env["curator"]
    u = curator_env["usage"]
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "a")
    u.mark_agent_created("a")

    captured = {}
    def _stub(prompt):
        captured["prompt"] = prompt
        return {"final": "", "summary": "s", "model": "", "provider": "",
                "tool_calls": [], "error": None}
    monkeypatch.setattr(c, "_run_llm_review", _stub)

    c.run_curator_review(synchronous=True, dry_run=True, consolidate=True)
    assert c.CURATOR_DRY_RUN_BANNER in captured["prompt"]




def test_run_review_synchronous_invokes_llm_stub(curator_env, monkeypatch):
    c = curator_env["curator"]
    u = curator_env["usage"]
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "a")
    u.mark_agent_created("a")

    calls = []
    def _stub(prompt):
        calls.append(prompt)
        return {
            "final": "stubbed-summary",
            "summary": "stubbed-summary",
            "model": "stub-model",
            "provider": "stub-provider",
            "tool_calls": [],
            "error": None,
        }
    monkeypatch.setattr(c, "_run_llm_review", _stub)

    captured = []
    c.run_curator_review(
        on_summary=lambda s: captured.append(s),
        synchronous=True,
        consolidate=True,
    )

    assert len(calls) == 1
    assert captured  # on_summary was called
    assert any("stubbed-summary" in s for s in captured)






















def test_cli_pin_refuses_bundled_skill(curator_env):
    from hermes_cli import curator as cli
    skills_dir = curator_env["home"] / "skills"
    _write_skill(skills_dir, "ship-skill")
    (skills_dir / ".bundled_manifest").write_text(
        "ship-skill:abc\n", encoding="utf-8",
    )

    class _A:
        skill = "ship-skill"

    rc = cli._cmd_pin(_A())
    assert rc == 1


# ---------------------------------------------------------------------------
# curator review-model resolution (canonical auxiliary.curator slot)
#
# Curator was unified with the rest of the aux task system in Apr 2026 so
# `hermes model` → auxiliary picker, the dashboard Models tab, and the full
# per-task config (timeout, base_url, api_key, extra_body) all work for it.
# Voscko report: curator.auxiliary.{provider,model} was advertised but never
# read. Fix wires curator through auxiliary.curator with a legacy fallback.
# ---------------------------------------------------------------------------






def test_review_runtime_passes_auxiliary_curator_credentials(curator_env):
    """Per-slot api_key/base_url must ride into resolve_runtime_provider (not main-only creds)."""
    curator = curator_env["curator"]
    cfg = {
        "model": {"provider": "openrouter", "default": "openai/gpt-5.5"},
        "auxiliary": {
            "curator": {
                "provider": "custom",
                "model": "local-mini",
                "api_key": "sk-curator-only",
                "base_url": "http://localhost:11434/v1",
            },
        },
    }
    binding = curator._resolve_review_runtime(cfg)
    assert binding.provider == "custom"
    assert binding.model == "local-mini"
    assert binding.explicit_api_key == "sk-curator-only"
    assert binding.explicit_base_url == "http://localhost:11434/v1"


def test_review_runtime_strips_blank_aux_credentials(curator_env):
    curator = curator_env["curator"]
    cfg = {
        "model": {"provider": "openrouter", "default": "openai/gpt-5.5"},
        "auxiliary": {
            "curator": {
                "provider": "openrouter",
                "model": "x/y",
                "api_key": "   ",
                "base_url": "",
            },
        },
    }
    binding = curator._resolve_review_runtime(cfg)
    assert binding.explicit_api_key is None
    assert binding.explicit_base_url is None




def test_review_runtime_ignores_auxiliary_credentials_when_using_main(curator_env):
    """Falling through to main model must not pick up stray auxiliary.curator secrets."""
    curator = curator_env["curator"]
    cfg = {
        "model": {"provider": "openrouter", "default": "openai/gpt-5.5"},
        "auxiliary": {
            "curator": {
                "provider": "auto",
                "model": "",
                "api_key": "must-not-leak",
                "base_url": "http://curator-slot-ignored/",
            },
        },
    }
    binding = curator._resolve_review_runtime(cfg)
    assert (binding.provider, binding.model) == ("openrouter", "openai/gpt-5.5")
    assert binding.explicit_api_key is None
    assert binding.explicit_base_url is None


def test_review_runtime_legacy_auxiliary_carry_credentials(curator_env):
    curator = curator_env["curator"]
    cfg = {
        "model": {"provider": "openrouter", "default": "openai/gpt-5.5"},
        "curator": {
            "auxiliary": {
                "provider": "custom",
                "model": "m",
                "api_key": "legacy-key",
                "base_url": "http://legacy/v1",
            },
        },
    }
    binding = curator._resolve_review_runtime(cfg)
    assert binding.explicit_api_key == "legacy-key"
    assert binding.explicit_base_url == "http://legacy/v1"


def test_review_model_auxiliary_curator_partial_override_falls_back(curator_env):
    """Only one of slot provider/model set → fall back to the main pair.

    Prevents half-configured overrides from sending an empty side to
    resolve_runtime_provider.
    """
    curator = curator_env["curator"]
    base_main = {"provider": "openrouter", "default": "openai/gpt-5.5"}

    cfg_provider_only = {
        "model": dict(base_main),
        "auxiliary": {"curator": {"provider": "openrouter", "model": ""}},
    }
    b = curator._resolve_review_runtime(cfg_provider_only)
    assert (b.provider, b.model) == ("openrouter", "openai/gpt-5.5")

    cfg_model_only = {
        "model": dict(base_main),
        "auxiliary": {"curator": {"provider": "auto", "model": "gpt-5.4-mini"}},
    }
    b = curator._resolve_review_runtime(cfg_model_only)
    assert (b.provider, b.model) == ("openrouter", "openai/gpt-5.5")



    # 4. web/src/pages/ModelsPage.tsx is checked at build time; the tsx
    #    array and this tuple share a ``Must match _AUX_TASK_SLOTS`` comment.




def test_review_fork_forwards_runtime_pool_and_overrides(curator_env, monkeypatch):
    """Curator must pass credential_pool + request_overrides from resolve_runtime_provider."""
    curator = curator_env["curator"]
    import importlib
    importlib.reload(curator)

    fake_pool = object()
    fake_overrides = {"extra_body": {"store": False}}
    captured = {}

    def _fake_resolve_runtime_provider(**kwargs):
        return {
            "provider": "custom",
            "api_key": "pool-token",
            "base_url": "https://hyper.charm.land/v1",
            "api_mode": "chat_completions",
            "credential_pool": fake_pool,
            "request_overrides": fake_overrides,
        }

    class _StubAgent:
        def __init__(self, *args, **kwargs):
            captured["kwargs"] = kwargs
            self._memory_write_origin = "assistant_tool"
            self._memory_nudge_interval = 0
            self._skill_nudge_interval = 0
            self._session_messages = []

        def run_conversation(self, user_message=None, **kwargs):
            return {"final_response": "ok"}

        def close(self):
            pass

    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {"model": {"provider": "custom:hyper-charm", "default": "glm-5.2"}},
    )
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"model": {"provider": "custom:hyper-charm", "default": "glm-5.2"}},
    )
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        _fake_resolve_runtime_provider,
    )
    monkeypatch.setattr("run_agent.AIAgent", _StubAgent)

    meta = curator._run_llm_review("review prompt")

    assert meta.get("error") is None, meta.get("error")
    assert captured["kwargs"]["credential_pool"] is fake_pool
    assert captured["kwargs"]["request_overrides"] == fake_overrides


def test_review_fork_receives_configured_reasoning(curator_env, monkeypatch):
    """#85153 class: the curator's review fork is an ``AIAgent()`` built from config, so ``agent.reasoning_effort``
    must reach it through the shared ``resolve_reasoning_config`` chokepoint (resolved against the review model)."""
    curator = curator_env["curator"]
    import importlib
    importlib.reload(curator)
    captured = {}
    cfg = {"model": {"provider": "openai-api", "default": "gpt-4o-mini"}, "agent": {"reasoning_effort": "none"}}

    class _StubAgent:
        def __init__(self, *args, **kwargs):
            captured["kwargs"] = kwargs
            self._memory_write_origin = "assistant_tool"
            self._memory_nudge_interval = 0
            self._skill_nudge_interval = 0
            self._session_messages = []

        def run_conversation(self, user_message=None, **kwargs):
            return {"final_response": "ok"}

        def close(self):
            pass

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kwargs: {"provider": "openai-api", "api_key": "k", "base_url": "https://api.openai.com/v1",
                          "api_mode": "codex_responses"},
    )
    monkeypatch.setattr("run_agent.AIAgent", _StubAgent)

    meta = curator._run_llm_review("review prompt")

    assert meta.get("error") is None, meta.get("error")
    assert captured["kwargs"]["reasoning_config"] == {"enabled": False}


def test_review_fork_uses_runtime_model_and_output_cap(curator_env, monkeypatch):
    curator = curator_env["curator"]
    import importlib
    importlib.reload(curator)
    captured = {}

    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {"model": {"provider": "custom:gateway", "default": "gateway"}},
    )
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"model": {"provider": "custom:gateway", "default": "gateway"}},
    )
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **_kwargs: {
            "provider": "custom",
            "model": "real-model-id",
            "api_key": "test-key",
            "base_url": "https://gateway.example/v1",
            "api_mode": "chat_completions",
            "max_output_tokens": 1234,
        },
    )

    class _StubAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self._session_messages = []

        def run_conversation(self, **_kwargs):
            return {"final_response": "ok"}

        def close(self):
            pass

    monkeypatch.setattr("run_agent.AIAgent", _StubAgent)
    result = curator._run_llm_review("review")

    assert result["error"] is None
    assert captured["model"] == "real-model-id"
    assert captured.get("max_tokens") is None




def test_review_fork_restricts_toolsets_to_skills_only(curator_env, monkeypatch):
    """The curator LLM fork must advertise only the skills toolset.

    ``terminal`` was removed from this fork for issue #96962: a terminal
    mv/cp/rm under the skills tree bypasses the skill ledger entirely, so the
    archive that followed snapshotted an already-stripped package and
    ``hermes curator rollback`` restored a hollow skill. Removing the toolset
    (rather than guarding terminal commands) closes every shell bypass by
    construction. Without ``enabled_toolsets=["skills"]`` on the AIAgent(...)
    call in ``_run_llm_review``, ``enabled_toolsets`` defaults to None and
    init_agent grants the fork the full default catalog (~30 tools) plus the
    context_engine (lcm_*) tools. Capturing the constructor kwarg is the sole
    assertion that distinguishes fixed from unfixed code.
    """
    curator = curator_env["curator"]

    # curator_env stubs _run_llm_review wholesale; exercise the real
    # implementation, so reload the module to restore it.
    import importlib
    importlib.reload(curator)

    captured = {}

    class _StubAgent:
        def __init__(self, *args, **kwargs):
            captured["enabled_toolsets"] = kwargs.get("enabled_toolsets", "UNSET")
            self._memory_write_origin = "assistant_tool"
            self._memory_nudge_interval = 0
            self._skill_nudge_interval = 0
            self._session_messages = []

        def run_conversation(self, user_message=None, **kwargs):
            return {"final_response": "no change"}

        def close(self):
            pass

    monkeypatch.setattr("run_agent.AIAgent", _StubAgent)

    meta = curator._run_llm_review("review prompt")

    # error is None proves the fork was actually constructed (capture ran).
    assert meta.get("error") is None, meta.get("error")
    assert captured.get("enabled_toolsets") == ["skills"], (
        "curator review fork did not pass enabled_toolsets=['skills'] to "
        "AIAgent; terminal must stay out (issue #96962) and the full default "
        "tool catalog (plus lcm_* context_engine tools) must not be "
        f"advertised; got {captured.get('enabled_toolsets')!r}"
    )


def test_review_fork_toolset_surface_excludes_execution_tools():
    """The fork's toolset kwarg must resolve to a surface with no shell access.

    ``terminal`` and ``process`` must stay out of the curator fork's resolved
    surface (issue #96962): a shell mv/cp/rm under the skills tree bypasses
    the skill ledger entirely, the archive that follows snapshots an
    already-stripped package, and ``hermes curator rollback`` restores a
    hollow skill. The call-site kwarg is pinned to ``["skills"]`` by the test
    above; this test pins the RESOLUTION, so an ``includes: ["terminal"]``
    added to the skills toolset definition — or a new execution tool merged
    into it — fails here even though the kwarg never changed.

    Registry-independent (``include_registry=False``): the boundary is the
    static toolset definition. A plugin registering a tool into "skills" is
    the user's own install decision, not the attack class this guard defends
    against.
    """
    from tools.toolsets import resolve_toolset

    surface = set(resolve_toolset("skills", include_registry=False))

    # The ledgered write surface is present in full.
    assert "skills_list" in surface
    assert "skill_view" in surface
    assert "skill_manage" in surface

    # The incident class stays out: no command execution, no background
    # process steering (stdin is a second unguarded write sink), and no
    # generic filesystem-write tool.
    for tool in ("terminal", "process_manage", "write_file", "patch",
                 "execute_code", "computer_use", "browser_exec"):
        assert tool not in surface, (
            f"execution/write tool {tool!r} leaked into the curator fork's "
            "surface via the skills toolset — un-ledgered skill mutations "
            f"become possible again (issue #96962); surface={sorted(surface)}"
        )




def test_review_fork_seeds_shared_read_marks(curator_env, monkeypatch):
    """The curator LLM fork must install a shared read-before-write marks store
    in its own context before ``run_conversation``.

    Regression for the dead-end refusal the consolidation pass hit in practice:
    ``mark_background_review_skill_read`` auto-creates a store when the
    ContextVar is unset, but tool workers run on COPIED contexts, so each
    worker's marks stayed private — a ``skill_view`` in one worker never
    satisfied the write guard in another, and every ``skill_manage`` patch was
    refused with "current SKILL.md content has not been loaded in this review
    turn". The background-review fork seeds a shared store up front
    (``agent/background_review.py``); the curator fork must do the same so
    every copied worker context shares ONE store.
    """
    curator = curator_env["curator"]
    importlib.reload(curator)
    from tools.skill_manager_guards import _background_review_read_paths

    monkeypatch.setattr(
        "hermes_cli.config.load_config",
        lambda: {"model": {"provider": "custom:gateway", "default": "gateway"}},
    )
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"model": {"provider": "custom:gateway", "default": "gateway"}},
    )
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **_kwargs: {
            "provider": "custom",
            "model": "m",
            "api_key": "k",
            "base_url": "https://gateway.example/v1",
            "api_mode": "chat_completions",
        },
    )

    observed = {}

    class _StubAgent:
        def __init__(self, **kwargs):
            self._memory_write_origin = "assistant_tool"
            self._memory_nudge_interval = 0
            self._skill_nudge_interval = 0
            self._session_messages = []

        def run_conversation(self, **_kwargs):
            observed["marks"] = _background_review_read_paths.get()
            return {"final_response": "ok"}

        def close(self):
            pass

    monkeypatch.setattr("run_agent.AIAgent", _StubAgent)
    result = curator._run_llm_review("review")

    assert result["error"] is None
    assert observed["marks"] is not None, (
        "curator LLM fork must seed a shared read-marks store before "
        "run_conversation, or every copied tool-worker context keeps private "
        "marks and the read-before-write guard refuses all patches"
    )


def test_threaded_llm_pass_keeps_callers_profile_scope(curator_env, tmp_path, monkeypatch):
    """#125032: the daemon ``curator-review`` thread must inherit the caller's contextvars (home
    override + secret scope), else on a multiplexed gateway it runs unscoped against the ROOT home."""
    from agent import secret_scope as ss
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    c, root = curator_env["curator"], curator_env["home"]
    profile = tmp_path / "profiles" / "served"
    (profile / "skills").mkdir(parents=True)
    seen = {}

    def _pass(prefix, auto_summary, dry_run, before_names):
        seen["home"] = get_hermes_home()
        seen["secret"] = ss.get_secret("CURATOR_PROBE_KEY")
        return f"{prefix}{auto_summary}; llm: stub", c._llm_meta("stub")

    monkeypatch.setattr(c, "_consolidation_pass", _pass)
    ss.set_multiplex_active(True)
    home_tok = set_hermes_home_override(profile)
    scope_tok = ss.set_secret_scope({"CURATOR_PROBE_KEY": "served"}, profile_home=str(profile))
    try:
        c.run_curator_review(synchronous=False, consolidate=True)
        for t in threading.enumerate():
            if t.name == "curator-review":
                t.join(timeout=10.0)
    finally:
        ss.reset_secret_scope(scope_tok)
        reset_hermes_home_override(home_tok)
        ss.set_multiplex_active(False)

    assert seen == {"home": profile, "secret": "served"}
    assert not (root / "skills" / ".curator_state").exists(), "thread wrote the ROOT home's state"
    state = json.loads((profile / "skills" / ".curator_state").read_text(encoding="utf-8-sig"))
    assert state["last_run_summary"].endswith("llm: stub")


# ---------------------------------------------------------------------------
# The slot's own api_mode reaches the review fork (#180500 follow-up)
# ---------------------------------------------------------------------------

_CURATOR_SLOT_GATEWAY = {"provider": "custom", "default": "claude-sonnet-4",
                         "base_url": "http://127.0.0.1:8080", "api_mode": "anthropic_messages"}


def _review_fork_kwargs(tmp_path, monkeypatch, slot):
    """Run the real ``_run_llm_review`` against a stub AIAgent and return its kwargs."""
    home = tmp_path / "curator-slot-api-mode"
    (home / "skills").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    import tools.skill_usage as usage

    importlib.reload(usage)
    from agent import curator

    importlib.reload(curator)
    captured = {}
    cfg = {"model": dict(_CURATOR_SLOT_GATEWAY), "auxiliary": {"curator": slot}}

    class _StubAgent:
        def __init__(self, *args, **kwargs):
            captured["kwargs"] = kwargs
            self._memory_nudge_interval = 0
            self._skill_nudge_interval = 0
            self._session_messages = []

        def run_conversation(self, user_message=None, **kwargs):
            return {"final_response": "ok"}

        def close(self):
            pass

    monkeypatch.setattr("hermes_cli.runtime_provider._get_model_config", lambda: dict(_CURATOR_SLOT_GATEWAY))
    monkeypatch.setattr("hermes_cli.runtime_provider.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda *a, **k: cfg)
    monkeypatch.setattr("run_agent.AIAgent", _StubAgent)
    meta = curator._run_llm_review("review prompt")
    assert meta.get("error") is None, meta.get("error")
    return captured["kwargs"]


def test_curator_slot_api_mode_reaches_the_fork_for_a_different_model(tmp_path, monkeypatch):
    kwargs = _review_fork_kwargs(tmp_path, monkeypatch, {"provider": "custom", "model": "review-fast",
                                                         "api_mode": "chat_completions"})

    assert kwargs["api_mode"] == "chat_completions"
    assert kwargs["model"] == "review-fast"


def test_curator_slot_api_mode_reaches_the_fork_for_the_configured_default(tmp_path, monkeypatch):
    kwargs = _review_fork_kwargs(tmp_path, monkeypatch, {"provider": "custom", "model": "claude-sonnet-4",
                                                         "api_mode": "chat_completions"})

    assert kwargs["api_mode"] == "chat_completions"
    assert kwargs["model"] == "claude-sonnet-4"


def test_curator_slot_without_api_mode_keeps_the_resolved_mode(tmp_path, monkeypatch):
    kwargs = _review_fork_kwargs(tmp_path, monkeypatch, {"provider": "custom", "model": "claude-sonnet-4"})

    assert kwargs["api_mode"] == "anthropic_messages"


# ---------------------------------------------------------------------------
# Automatic pass archive ceiling
# ---------------------------------------------------------------------------

def _write_expired_skills(curator_env, count: int, *, days: int = 200, prefix: str = "expired"):
    skills_dir = curator_env["home"] / "skills"
    u = curator_env["usage"]
    names = []
    for i in range(count):
        name = f"{prefix}-{i:02d}"
        _write_skill(skills_dir, name)
        _backdate(u, name, days)
        names.append(name)
    return names


def test_archive_cap_stops_a_mass_archive_in_one_pass(curator_env, monkeypatch):
    """A forward clock jump (or a corrupted ledger) puts *every* inactivity anchor past
    archive_cutoff at the same instant, so one idle tick would archive the whole library
    before the user sees a single prompt. The ceiling stops the pass and counts the
    skipped skills as capped so the run summary shows what was withheld.
    """
    c = curator_env["curator"]
    u = curator_env["usage"]
    _write_expired_skills(curator_env, 15)
    monkeypatch.setattr(c, "_load_config", lambda: {"max_archives_per_run": 10})

    counts = c.apply_automatic_transitions()

    assert counts["archived"] == 10
    assert counts["capped"] == 5
    archived = [n for n, rec in u.load_usage().items() if rec["state"] == u.STATE_ARCHIVED]
    assert len(archived) == 10, "the ceiling bounds real transitions, not just the counter"


def test_archive_cap_default_applies_without_config(curator_env):
    """No ``curator.max_archives_per_run`` key → the shipped default bounds the pass."""
    c = curator_env["curator"]
    assert c.get_max_archives_per_run() == c.DEFAULT_MAX_ARCHIVES_PER_RUN
    assert c.DEFAULT_MAX_ARCHIVES_PER_RUN >= 1


def test_archive_cap_zero_disables_the_ceiling(curator_env, monkeypatch):
    """0 means "ceiling off", which is why the reader is not ``_bounded_count``: flooring a
    disabled ceiling to 1 would archive exactly one skill per pass, forever."""
    c = curator_env["curator"]
    _write_expired_skills(curator_env, 12)
    monkeypatch.setattr(c, "_load_config", lambda: {"max_archives_per_run": 0})

    counts = c.apply_automatic_transitions()

    assert counts["archived"] == 12
    assert counts["capped"] == 0


def test_negative_archive_cap_is_treated_as_disabled(curator_env, monkeypatch):
    """A negative ceiling is as meaningless as a negative day count, but it must not be
    floored to 1 — that would silently pin the curator to one archive per pass instead of
    either honouring the user's intent or falling back to the safe default."""
    c = curator_env["curator"]
    monkeypatch.setattr(c, "_load_config", lambda: {"max_archives_per_run": -5})
    assert c.get_max_archives_per_run() == 0


def test_archive_cap_does_not_throttle_stale_transitions(curator_env, monkeypatch):
    """The ceiling guards archives only: skills that merely cross stale_cutoff must keep
    transitioning, or a capped pass would leave half the library neither stale nor
    archived and the next pass would re-scan it forever.
    """
    c = curator_env["curator"]
    u = curator_env["usage"]
    _write_expired_skills(curator_env, 3)
    # 20 days: past stale_after_days (14), well short of archive_after_days (30).
    _write_expired_skills(curator_env, 4, days=20, prefix="recent")
    monkeypatch.setattr(c, "_load_config", lambda: {"max_archives_per_run": 1})

    counts = c.apply_automatic_transitions()

    assert counts["archived"] == 1
    assert counts["capped"] == 2
    states = u.load_usage()
    assert sum(1 for rec in states.values() if rec["state"] == u.STATE_STALE) == 4



def _active_names(u):
    return [n for n, rec in u.load_usage().items() if rec["state"] == u.STATE_ACTIVE]


def test_second_automatic_pass_cannot_finish_a_capped_mass_archive(curator_env, monkeypatch):
    """The ceiling bounds one pass, not the incident. The skills it withheld stay equally
    expired, so without a persisted hold the next unattended pass (default: 7 days later)
    archives the remainder and the library still ends up empty — just slower. This is the
    reviewer's scenario: two passes, no new genuine use, no clock correction.
    """
    c = curator_env["curator"]
    u = curator_env["usage"]
    _write_expired_skills(curator_env, 15)
    monkeypatch.setattr(c, "_load_config", lambda: {"max_archives_per_run": 10})

    first = c.run_curator_review(synchronous=True, consolidate=False, trigger="scheduled")
    assert first["auto_transitions"]["archived"] == 10
    assert first["auto_transitions"]["capped"] == 5
    assert c.get_archive_hold() is not None, "hitting the ceiling must persist a hold"

    second = c.run_curator_review(synchronous=True, consolidate=False, trigger="scheduled")
    assert second["auto_transitions"]["archived"] == 0
    assert second["auto_transitions"]["held"] == 5
    assert len(_active_names(u)) == 5, "a second unattended pass finished the mass archive"


def test_hold_keeps_automatic_archiving_frozen_across_many_passes(curator_env, monkeypatch):
    """Three consecutive unattended passes must leave the library untouched, not drain it 5 at a time."""
    c = curator_env["curator"]
    u = curator_env["usage"]
    _write_expired_skills(curator_env, 15)
    monkeypatch.setattr(c, "_load_config", lambda: {"max_archives_per_run": 10})
    c.run_curator_review(synchronous=True, consolidate=False, trigger="scheduled")

    for _ in range(3):
        counts = c.run_curator_review(synchronous=True, consolidate=False, trigger="scheduled")["auto_transitions"]
        assert counts["archived"] == 0
    assert len(_active_names(u)) == 5
    assert c.get_archive_hold()["passes"] >= 2, "repeated held passes are counted, not silently absorbed"


def test_manual_run_respects_the_hold_until_force_archive(curator_env, monkeypatch):
    """Typing ``hermes curator run`` is routine; it must not be the way a mass archive silently completes.
    Only --force-archive states the intent, and it lifts the hold for that pass."""
    c = curator_env["curator"]
    u = curator_env["usage"]
    _write_expired_skills(curator_env, 15)
    monkeypatch.setattr(c, "_load_config", lambda: {"max_archives_per_run": 10})
    c.run_curator_review(synchronous=True, consolidate=False, trigger="scheduled")

    manual = c.run_curator_review(synchronous=True, consolidate=False, trigger="manual")
    assert manual["auto_transitions"]["archived"] == 0
    assert manual["auto_transitions"]["held"] == 5
    assert c.get_archive_hold() is not None

    forced = c.run_curator_review(
        synchronous=True, consolidate=False, trigger="manual", force_archive=True)
    assert forced["auto_transitions"]["archived"] == 5
    assert forced["auto_transitions"]["capped"] == 0
    assert c.get_archive_hold() is None, "explicit intent must clear the hold"
    assert _active_names(u) == []


def test_hold_lifts_itself_once_the_anomaly_clears(curator_env, monkeypatch):
    """If the user corrects the clock or re-anchors the ledger, the next pass finds nothing to archive.
    That is the hold's exit condition without a human command — otherwise a corrected install would sit
    frozen forever."""
    c = curator_env["curator"]
    u = curator_env["usage"]
    _write_expired_skills(curator_env, 12)
    monkeypatch.setattr(c, "_load_config", lambda: {"max_archives_per_run": 10})
    c.run_curator_review(synchronous=True, consolidate=False, trigger="scheduled")
    assert c.get_archive_hold() is not None

    # Simulate the repair: every remaining skill gets a fresh genuine activity stamp.
    data = u.load_usage()
    fresh = datetime.now(UTC).isoformat()
    for name, rec in data.items():
        if rec["state"] != u.STATE_ARCHIVED:
            rec["last_activity_at"] = fresh
            rec["last_used_at"] = fresh
    u.save_usage(data)

    counts = c.run_curator_review(synchronous=True, consolidate=False, trigger="scheduled")["auto_transitions"]
    assert counts["held"] == 0
    assert c.get_archive_hold() is None, "a hold with nothing left to withhold is stale state"


def test_locked_skill_survives_cap_and_hold_and_is_not_counted_as_held(curator_env, monkeypatch):
    """AD-HOC CROSS-CHECK (main's per-skill lock x this PR's archive hold): a locked skill is
    filtered before the cap/hold branch, so neither the cap, the hold, nor --force-archive may
    archive it, and it must not inflate the ``held`` counter that decides when the hold lifts."""
    c = curator_env["curator"]
    u = curator_env["usage"]
    names = _write_expired_skills(curator_env, 3)
    locked = names[0]
    assert u.set_locked(locked, True) is True
    monkeypatch.setattr(c, "_load_config", lambda: {"max_archives_per_run": 1})

    first = c.run_curator_review(synchronous=True, consolidate=False, trigger="scheduled")
    at = first["auto_transitions"]
    assert at["archived"] == 1
    assert at["capped"] == 1, "only the unlocked survivor reaches the cap branch"
    assert at["held"] == 0
    assert c.get_archive_hold() is not None, "hitting the ceiling must persist a hold"
    assert u.load_usage()[locked]["state"] != u.STATE_ARCHIVED

    second = c.run_curator_review(synchronous=True, consolidate=False, trigger="scheduled")
    at2 = second["auto_transitions"]
    assert at2["archived"] == 0
    assert at2["held"] == 1, "a locked skill must not be counted as withheld"
    assert u.load_usage()[locked]["state"] != u.STATE_ARCHIVED

    forced = c.run_curator_review(
        synchronous=True, consolidate=False, trigger="manual", force_archive=True)
    assert forced["auto_transitions"]["archived"] == 1
    assert u.load_usage()[locked]["state"] != u.STATE_ARCHIVED, \
        "explicit force-archive still must not touch a locked skill"
    assert c.get_archive_hold() is None
