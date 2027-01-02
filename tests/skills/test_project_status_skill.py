"""weekly-review-planning project_status.py: cited, offline budget reconciliation.

Runs the shipped script as a subprocess with every socket refused, so the
status it prints is proven to come from the workbook alone.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[2] / "skills/productivity/weekly-review-planning"
          / "scripts/project_status.py")

# Child bootstrap: any socket use raises, then the script runs as __main__.
_OFFLINE = (
    "import runpy, socket, sys\n"
    "def _refuse(*a, **k): raise OSError('network disabled for this run')\n"
    "socket.socket = _refuse; socket.create_connection = _refuse; socket.getaddrinfo = _refuse\n"
    "sys.argv = sys.argv[1:]\n"
    "runpy.run_path(sys.argv[0], run_name='__main__')\n"
)

BUDGET_CSV = (
    "Project ID,Project,Planned,Actual\n"
    "PRJ-101,Website Redesign,\"10,000\",\"12,400.50\"\n"
    "PRJ-1010,Website Redesign Phase 2,8000,7000\n"
    "PRJ-202,Data Migration,5000,\n"
)

TASKS = [
    {"title": "Fix checkout copy", "project_id": "PRJ-101", "status": "open"},
    {"title": "Launch review", "project_id": "PRJ-101", "status": "done"},
    {"title": "Phase 2 scoping", "project_id": "PRJ-1010", "status": "open"},
    {"title": "Cut-over rehearsal", "project_id": "PRJ-202", "status": "in progress"},
    {"title": "Website Redesign retro", "status": "open"},
]


def _run(tmp_path: Path, *extra: str, tasks=TASKS):
    budget = tmp_path / "budget.csv"
    budget.write_text(BUDGET_CSV, encoding="utf-8")
    tasks_file = tmp_path / "tasks.json"
    tasks_file.write_text(json.dumps(tasks), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-c", _OFFLINE, str(SCRIPT), "--workbook", str(budget),
         "--sheet", "Budget", "--tasks", str(tasks_file), "--as-of", "2026-12-11", *extra],
        capture_output=True, text=True, encoding="utf-8", check=False)
    return proc.returncode, json.loads(proc.stdout) if proc.stdout.strip() else proc.stderr


def test_ids_join_exactly_unknown_actual_stays_unknown_and_status_cites_cells(tmp_path):
    code, out = _run(tmp_path)
    assert code == 0, out
    projects = {p["project_id"]: p for p in out["projects"]}

    over = projects["PRJ-101"]
    assert over["over_budget"] is True and over["variance"] == pytest.approx(2400.50)
    assert over["actual"]["cell"] == "Budget!D2" and over["planned"]["cell"] == "Budget!C2"
    assert over["open_tasks"] == ["Fix checkout copy"]
    # A similarly named project is its own row with its own tasks and figures.
    sibling = projects["PRJ-1010"]
    assert sibling["over_budget"] is False and sibling["open_tasks"] == ["Phase 2 scoping"]

    missing = projects["PRJ-202"]
    assert missing["actual"]["state"] == "unknown" and missing["actual"]["value"] is None
    assert missing["variance"] is None and missing["over_budget"] is None

    draft = out["status_draft"]
    assert "actual 12,400.50 vs planned 10,000.00 (Budget!D2, Budget!C2), 2,400.50 over budget" in draft
    assert "PRJ-202 Data Migration: actual spend unknown (Budget!D4 blank)" in draft
    assert "as of 2026-12-11" in draft
    # A task carrying only a name is never fuzzy-joined onto a project.
    assert [u["reason"] for u in out["unmatched_tasks"]] == ["no project_id"]


def test_private_only_stops_without_a_verified_local_route(tmp_path):
    code, out = _run(tmp_path, "--private-only", "--route-base-url", "https://api.example.com/v1")
    assert code == 3 and "stop" in out["error"]
    code, out = _run(tmp_path, "--private-only", "--route-base-url", "http://127.0.0.1:11434/v1")
    assert code == 0 and out["projects"]


def test_non_finite_actual_is_unknown_and_sub_cent_figures_are_quoted_exactly(tmp_path):
    budget = tmp_path / "odd.csv"
    budget.write_text("Project ID,Project,Planned,Actual\nP1,A,100,NaN\nP2,B,100,Infinity\n"
                      "P3,C,100,100.004\n", encoding="utf-8")
    tasks = tmp_path / "t.json"
    tasks.write_text(json.dumps([{"project_id": p} for p in ("P1", "P2", "P3")]), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-c", _OFFLINE, str(SCRIPT), "--workbook", str(budget), "--tasks",
         str(tasks), "--as-of", "2026-12-11"],
        capture_output=True, text=True, encoding="utf-8", check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    projects = {p["project_id"]: p for p in out["projects"]}
    for pid in ("P1", "P2"):
        assert projects[pid]["actual"]["state"] == "unknown" and projects[pid]["variance"] is None
    assert "actual 100.004 vs planned 100.00 (odd.csv!D4, odd.csv!C4), 0.004 over budget" \
        in out["status_draft"]
