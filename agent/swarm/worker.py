"""The process behind a swarm run: executes the script, records the steps, reports how it ended."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import runpy
import signal
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Optional

from agent.i18n import t
from agent.swarm import runtime, script
from agent.swarm.journal import Journal
from agent.swarm.runs import Run, clear_results, command

logger = logging.getLogger(__name__)

_OUTPUT_TAIL = 2000  # characters of the script's own output quoted in the summary
_FAILURES_SHOWN = 10


def work(run: Run, *, skip_pilot: bool = False) -> int:
    """Run the script to its end, a pause or a stop. Returns the process's exit code."""
    lock = run.lock()
    if lock is None:
        print(t("swarm.already_running", id=run.id), file=sys.stderr)
        return 1
    request = run.request
    source = Path(request["script"])
    previous = run.state()
    journal = Journal(run.folder / "journal.jsonl", write=True)
    execution = script.Execution(journal, run.results, skip_pilot=skip_pilot)
    clear_results(run)
    (run.folder / "summary.md").unlink(missing_ok=True)
    facts: dict[str, Any] = {
        "pid": os.getpid(), "script_sha": hashlib.sha256(source.read_bytes()).hexdigest(),
        "cut_off": journal.cut_off}
    facts["script_changed"] = previous.get("script_sha") not in (None, facts["script_sha"])
    run.set_state("running", **facts)
    _watch_for_stop(run)
    with open(run.folder / "output.txt", "w", encoding="utf-8", buffering=1) as output:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            # A stop may have come while this process was starting.
            state, reason = ("stopped", "") if run.stop_file.exists() else _execute(source, request, execution)
    if state == "done":
        journal.forget_unreached()
    facts.update(reason=reason, replayed=execution.replayed, difference=journal.difference,
                 branch_errors=execution.branch_errors, counts=journal.counts())
    (run.folder / "summary.md").write_text(summary(run, state, facts, journal), encoding="utf-8")
    journal.close()
    runtime.close_hosts()
    run.set_state(state, **facts)
    os.close(lock)
    return 0


def _execute(source: Path, request: dict[str, Any], execution: script.Execution) -> tuple[str, str]:
    """``(state, reason)`` of the script's run."""
    os.chdir(request["cwd"])
    sys.argv = [str(source), *request["args"]]
    sys.path.append(str(source.parent))  # last: a cron.py or utils.py beside the script must not replace Hermes's own
    try:
        with script.executing(execution):
            runpy.run_path(str(source), run_name="__main__")
        return "done", ""
    except script.SwarmStopped:
        return "stopped", ""
    except script.SwarmPaused as exc:
        return "paused", str(exc)
    except SystemExit as exc:
        return ("done", "") if exc.code in (None, 0) else ("failed", f"exit {exc.code}")
    except Exception as exc:  # health: allow BLE001 -- the user's script; its error is the run's outcome
        traceback.print_exc()
        return ("stopped", "") if runtime.stop_requested() else ("failed", f"{type(exc).__name__}: {exc}")


def _watch_for_stop(run: Run) -> None:
    """``hermes swarm stop`` leaves a file, which works the same on every OS; a terminate signal counts as one."""
    asked = threading.Event()

    def watch() -> None:
        while not run.stop_file.exists() and not asked.wait(0.5):
            pass
        runtime.stop_agents("The swarm run was stopped.")

    signal.signal(signal.SIGTERM, lambda *_: asked.set())
    # health: allow HX012 -- one profile per worker process; the thread reads no scope
    threading.Thread(target=watch, name="swarm-stop", daemon=True).start()


def summary(run: Run, state: str, facts: dict[str, Any], journal: Journal) -> str:
    """The short report: what the chat that started the run gets, instead of every result."""
    counts = facts["counts"]
    lines = [t(f"swarm.ended.{state}", id=run.id, reason=facts["reason"]),
             t("swarm.counts", **counts, replayed=facts["replayed"])]
    lines += resume_notes(facts)
    failed = journal.steps(lambda r: r["e"] == "end" and r["status"] != "completed")
    problems = [f"{r['label']}: {r['status']}: {' '.join(r['error'].split())[:200]}" for r in failed]
    problems += facts["branch_errors"]
    lines += [f"- {problem}" for problem in problems[:_FAILURES_SHOWN]]
    if len(problems) > _FAILURES_SHOWN:
        lines.append(t("swarm.more_failures", count=len(problems) - _FAILURES_SHOWN))
    lines.append(t("swarm.results_in", folder=run.results))
    if state != "done" or problems:
        lines.append(t("swarm.resume_hint", command=command("resume", run.id)))
    if printed := _tail(run.folder / "output.txt"):
        lines += ["", t("swarm.script_printed"), printed]
    return "\n".join(lines) + "\n"


def resume_notes(facts: dict[str, Any]) -> list[str]:
    """What a resume did not simply replay, and why."""
    notes = [t("swarm.script_changed")] if facts.get("script_changed") else []
    difference: Optional[dict[str, str]] = facts.get("difference")
    if difference:
        notes.append(t(f"swarm.difference.{difference['why']}", label=difference["label"]))
    if cut_off := facts.get("cut_off"):
        notes.append(t("swarm.cut_off", count=len(cut_off), labels="; ".join(cut_off[:5])))
    return notes


def _tail(path: Path) -> str:
    text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    return text if len(text) <= _OUTPUT_TAIL else "…" + text[-_OUTPUT_TAIL:]
