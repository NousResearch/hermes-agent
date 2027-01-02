"""Cron imports remain usable when a daemon spans an on-disk upgrade.

A long-running scheduler already has ``hermes_cli.sqlite_util`` and ``cron.jobs`` cached from
BEFORE the upgrade; the first lazy import of a cron store afterwards must not need names those
stale modules lack (``scheduler_prompt._build_job_prompt`` imports ``cron.notepad`` unguarded, so
an ``ImportError`` there fails every job tick until restart).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_SKEW_SCRIPT = """
import sys, types
import hermes_cli.sqlite_util as sqlite_util
import cron.jobs as jobs

# The pre-upgrade sqlite_util only had add_column_if_missing / write_txn.
for name in ("open_db", "transaction"):
    delattr(sqlite_util, name)
sys.modules.pop("cron.{store}", None)

import cron.{store}
"""

_OCCURRENCES_SKEW_SCRIPT = """
from datetime import datetime, timedelta, timezone
import cron.jobs as jobs

# Model a daemon that loaded cron.jobs before these constants existed, then
# lazy-loads the newer occurrences module from disk during a due scan.
for name in ("FIRE_CLAIM_SKEW_SECONDS", "FIRE_CLAIM_TTL_SECONDS"):
    delattr(jobs, name)

from cron.occurrences import completed_occurrence, unclaimed_pending_slot

assert not completed_occurrence({"id": "job"}, "2026-01-01T00:00:00+00:00")

# A slot stamped by another owner whose lease has lapsed is restored: the TTL comparison runs.
now = datetime.now(timezone.utc)
stale = (now - timedelta(hours=1)).isoformat()
job = {"id": "job", "schedule": {"kind": "interval"},
       "pending_slot": {"scheduled_at": stale, "at": stale, "by": "other-machine"}}
assert unclaimed_pending_slot(job, now) == stale
"""

_SKILLS_HEAL_SKEW_SCRIPT = """
import cron.jobs as jobs

# Model a daemon that loaded cron.jobs before the skills heal existed in the store.
for name in ("_skill_list_items", "_normalize_skill_list"):
    if hasattr(jobs, name):
        delattr(jobs, name)

# A sibling that heals via the stdlib-only leaf must still work: prompt assembly is imported
# standalone, so it cannot lean on cron.jobs attrs a stale daemon lacks.
from cron.scheduler_prompt import _job_skill_names
assert _job_skill_names({"skills": ["['x']"]}) == ["x"]
"""


@pytest.mark.parametrize("store", ["notepad", "incidents", "executions", "delivery_queue"])
def test_lazy_cron_stores_import_against_pre_upgrade_sqlite_util(store):
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", _SKEW_SCRIPT.format(store=store)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_occurrences_resolve_fire_claim_constants_without_cached_jobs_exports():
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", _OCCURRENCES_SKEW_SCRIPT],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_pre_upgrade_queue_can_still_drain_after_loading_new_outcomes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    script = """
import inspect, sys
from cron import delivery_queue as queue

queue.enqueue("pending", {"id": "job"}, "answer")
# A scheduler that loaded the queue before delivery reporting read it holds only the public
# functions the queue had then; the reporter it lazy-loads from disk must not need any other.
PRE_UPGRADE = {"queue_path", "enqueue", "get_status", "claim_next", "recover_abandoned", "drain",
               "enqueue_and_wait"}
for name, value in list(vars(queue).items()):
    if (inspect.isfunction(value) and value.__module__ == queue.__name__
            and not name.startswith("_") and name not in PRE_UPGRADE):
        delattr(queue, name)
sys.modules.pop("cron.delivery_outcome")
sent = []
queue.drain(lambda job, text, failed: sent.append(text))
assert sent == ["answer"]
assert queue.get_status("pending")["status"] == "delivered"
"""
    subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[2], check=True)


def test_prompt_skills_heal_without_cached_jobs_exports():
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", _SKILLS_HEAL_SKEW_SCRIPT],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
