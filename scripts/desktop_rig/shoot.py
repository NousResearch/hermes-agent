"""``shoot``: run one scenario file against every leg of a run and collect its shots."""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

from scripts.desktop_rig.cdp import Leg
from scripts.desktop_rig.rig import WINDOW, Run

LATEST = "latest.json"  # the last successful attempt's shots


def load_scenario(path: Path):
    spec = importlib.util.spec_from_file_location(f"desktop_rig_scenario_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load scenario {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise SystemExit(f"{path} defines no run(leg)")
    return module


def check(results: dict, expectations: list[str]) -> list[str]:
    """Failures for ``LEG.KEY=VALUE`` expectations against the legs' recorded values."""
    failures = []
    for text in expectations:
        target, _, want = text.partition("=")
        leg, _, key = target.partition(".")
        got = results.get(leg, {}).get("records", {}).get(key)
        if str(got) != want:
            failures.append(f"{leg}.{key}: expected {want!r}, got {got!r}")
    return failures


def shoot(run: Run, scenario: Path, only: list[str], expectations: list[str]) -> dict:
    module = load_scenario(scenario)
    out = run.dir / "shots"
    out.mkdir(exist_ok=True)
    # The attempt's own file list is what `publish` uploads: drop the last one first, so a
    # failed attempt (which may have overwritten some legs' PNGs, or missed an --expect)
    # leaves nothing to publish.
    (out / LATEST).unlink(missing_ok=True)
    results, shots = {}, []
    for row in run.state["legs"]:
        if only and row["name"] not in only:
            continue
        started = time.monotonic()
        leg = Leg(row["name"], row["page_ws"], out, WINDOW)
        try:
            leg.assert_redesign_shell(timeout=120)
            leg.dismiss_first_run()
            module.run(leg)
        finally:
            leg.close()
        shots.extend(leg.shots.values())
        results[row["name"]] = {"shots": leg.shots, "records": leg.records,
                                "seconds": round(time.monotonic() - started, 1)}
    (out / f"{scenario.stem}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    failed = check(results, expectations)
    if not failed:  # shots that fail their own --expect are not evidence to publish
        (out / LATEST).write_text(json.dumps({"scenario": str(scenario), "shots": sorted(shots)}, indent=1),
                                  encoding="utf-8")
    return {"run": run.id, "scenario": str(scenario), "legs": results, "failed": failed}
