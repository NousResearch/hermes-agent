"""The migrate-store kill matrix.

Every case runs the real CLI entry (``hermes sessions migrate-store --yes``, or ``--rollback restore --yes``) in a
subprocess through ``kill_wrapper.py`` on its own copy of one fixture home, kills it at one point (SIGKILL, or SIGINT
for a Ctrl-C), then checks: the exit is -9 or 130 (else the case is void); the invariant holds (``invariant``); before
the switch, a normal open of the store (as a gateway start does) gives the legacy store with rows identical to the
pre-run snapshot, and while a sqlite-v2 state.db sits under config ``sqlite`` that open refuses without writing; a rerun of
the unmodified command exits 0; and the result equals an uninterrupted run of the same fixture (staged fingerprint,
CHECKS all_pass, config ``sqlite-v2``, backup sha256). Rollback cases start from a switched home and end with
``sha256(state.db) == MANIFEST.sha256`` and config ``sqlite``.

The cases run concurrently in one module fixture (each is three subprocesses); one test per case asserts its outcome.
"""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from persistence.sqlite_v2.migrate import _forward, _reverse
from persistence.sqlite_v2.migrate._layout import V2_FILES
from persistence.sqlite_v2.migrate._runner import ChunkedStep
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw

FORWARD = ["sessions", "migrate-store", "--yes"]
RESTORE = ["sessions", "migrate-store", "--rollback", "restore", "--yes"]
REVERSE = ["sessions", "migrate-store", "--rollback", "reverse", "--yes"]
ARGV = {"forward": FORWARD, "restore": RESTORE, "reverse": REVERSE}
CLOCK = 1_790_000_000.0
CHUNK = 3
VM_STEPS = (1, 1_000, 100_000)


def _case(cid: str, kind: str, target: Any = None, n: int | None = None, *, sig: str = "KILL",
          flow: str = "forward") -> dict[str, Any]:
    return {"id": cid, "kind": kind, "target": target, "n": n, "signal": sig, "flow": flow,
            "argv": ARGV[flow], "clock": CLOCK, "chunk": CHUNK}


def _points(group: str, names: list[str]) -> list[dict[str, Any]]:
    return [_case(f"{group}-{name}", "point", name) for name in names]


def build_cases() -> list[dict[str, Any]]:
    """The matrix: every phase boundary P0 to P8, every P3 step, P4, P5's four points, P6, every switch step, P8,
    the rollback restore points, and a Ctrl-C per phase group."""
    steps = list(_forward.STEPS)
    cases: list[dict[str, Any]] = []
    cases += _points("P0", ["P0:reserved", "P0:holders", "P0:quiet"])
    cases.append(_case("P0-ctrlc", "point", "P0:holders", sig="INT"))
    cases.append(_case("P1-inside-copy", "backup_copy"))
    cases += _points("P1", ["P1:copied", "P1:manifest", "P1:renamed", "P1:done"])
    cases.append(_case("P1-ctrlc", "point", "P1:copied", sig="INT"))
    cases += _points("P2", ["P2:entry", "P2:done"])
    cases += [_case(f"P2-ddl-{name}", "ddl_vm", name, 50) for name in V2_FILES]
    cases.append(_case("P2-ctrlc", "point", "P2:entry", sig="INT"))
    cases += _points("P3", ["P3:entry", "P3:done"])
    for step in steps:
        cases.append(_case(f"P3-{step.name}-entry", "step", step.name))
        cases += [_case(f"P3-{step.name}-vm{n}", "vm", step.name, n) for n in VM_STEPS]
        if isinstance(step, ChunkedStep):
            cases.append(_case(f"P3-{step.name}-between-chunks", "chunk", step.name, 2))
    if steps:
        cases.append(_case("P3-ctrlc", "step", steps[0].name, sig="INT"))
    cases += _points("P4", ["P4:entry", "P4:done"])
    cases.append(_case("P4-inside-feed", "func", "persistence.sqlite_v2.projections.search_feeder:feed_now"))
    cases.append(_case("P4-ctrlc", "point", "P4:entry", sig="INT"))
    cases += _points("P5", ["P5:fk:payloads.db", "P5:optimized:projections.db", "P5:checkpointed:state.db",
                            "P5:fingerprint", "P5:done"])
    cases.append(_case("P5-ctrlc", "point", "P5:optimized:state.db", sig="INT"))
    cases += _points("P6", ["P6:entry", "P6:written", "P6:done"])
    cases.append(_case("P6-inside-checks", "checks_vm", None, 1_000))
    cases.append(_case("P6-ctrlc", "point", "P6:entry", sig="INT"))
    cases += _points("P7", ["P7:planned", "P7:sidecars", "P7:linked", "P7:siblings", "P7:state-replaced", "P7:replaced",
                            "P7:config-written", "P7:configured", "P7:done"])
    cases.append(_case("P7-config-temp-before-replace", "config_replace"))
    cases.append(_case("P7-ctrlc-linked", "point", "P7:linked", sig="INT"))
    cases.append(_case("P7-ctrlc-replaced", "point", "P7:replaced", sig="INT"))
    cases += _points("P8", ["P8:entry", "P8:released"])
    cases.append(_case("P8-ctrlc", "point", "P8:entry", sig="INT"))
    for name in ("R:planned", "R:copying", "R:verified", "R:linked", "R:state-replaced", "R:replaced", "R:config",
                 "R:config-written", "R:configured"):
        cases.append(_case(f"rollback-{name}", "point", name, flow="restore"))
    cases.append(_case("rollback-config-temp-before-replace", "config_replace", flow="restore"))
    cases.append(_case("rollback-ctrlc", "point", "R:linked", sig="INT", flow="restore"))
    for name in ("RV:entry", "RV:built", "RV:staged", "R:linked", "R:state-replaced", "R:replaced", "R:config",
                 "R:configured"):
        cases.append(_case(f"reverse-{name}", "point", name, flow="reverse"))
    for step in _reverse.STEPS:
        cases.append(_case(f"reverse-{step.name}-entry", "step", step.name, flow="reverse"))
        if isinstance(step, ChunkedStep):
            cases.append(_case(f"reverse-{step.name}-between-chunks", "chunk", step.name, 2, flow="reverse"))
    cases.append(_case("reverse-config-temp-before-replace", "config_replace", flow="reverse"))
    cases.append(_case("reverse-ctrlc", "point", "RV:built", sig="INT", flow="reverse"))
    return cases


CASES = build_cases()
print(f"migrate-store kill matrix: {len(CASES)} cases")


def _final(home: Path) -> dict[str, Any]:
    work = home / "state.db.v2-migration"
    led = kw.read_json(work / "MIGRATION.json") or {}
    checks = kw.read_json(work / "CHECKS.json") or {}
    return {"fingerprint": led.get("phases", {}).get("P5", {}).get("staged_fingerprint"),
            "all_pass": checks.get("all_pass"), "provider": kw.provider(home), "kind": kw.store_kind(home / "state.db"),
            "backup_sha256": (led.get("backup") or {}).get("sha256"), "phase": led.get("phase"),
            "backups": len(list(home.glob("state.db.pre-v2-*"))),
            "state_sha256": kw.sha(home / "state.db") if (home / "state.db").exists() else None}


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("killmatrix")
    template = kw.build_template(root / "template" / "home")
    snapshot = kw.canonical(template / "state.db")
    switched = root / "switched" / "home"
    shutil.copytree(template, switched)
    synthetic = kw.make_switched(switched)
    reference_home = root / "reference" / "home"
    shutil.copytree(template, reference_home)
    measure = root / "reference" / "vm.json"
    ref = kw.run(reference_home, {**_case("reference", "measure"), "measure": str(measure)})
    reference = {"exit": ref.returncode, "out": (ref.stdout + ref.stderr)[-3000:], **_final(reference_home),
                 "vm": kw.read_json(measure) or {}}
    migrated = root / "migrated" / "home"
    shutil.copytree(reference_home, migrated)
    reversed_home = root / "reversed" / "home"
    shutil.copytree(reference_home, reversed_home)
    rev = kw.run(reversed_home, _case("reference-reverse", "none", flow="reverse"))
    reverse = {"exit": rev.returncode, "out": (rev.stdout + rev.stderr)[-3000:],
               "canonical": kw.canonical(reversed_home / "state.db") if rev.returncode == 0 else None}
    return {"root": root, "template": template, "snapshot": snapshot, "switched": switched, "synthetic": synthetic,
            "reference": reference, "migrated": migrated, "reverse": reverse}


def _run_case(world: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    d = world["root"] / "cases" / case["id"].replace(":", "_")
    home = d / "home"
    shutil.copytree({"forward": world["template"], "restore": world["switched"],
                     "reverse": world["migrated"]}[case["flow"]], home)
    case = dict(case, home=str(home), marker=str(d / "marker.json"))
    if case["kind"] == "vm":
        measured = world["reference"]["vm"].get(case["target"])
        if measured and case["n"] >= measured:
            # the fixture's step is shorter than n VM steps: kill halfway through it, still inside its transaction
            case["clamped_from"], case["n"] = case["n"], max(1, measured // 2)
    out: dict[str, Any] = {"case": case}
    run = kw.run(home, case)
    out["exit"] = run.returncode
    out["tail"] = (run.stdout + run.stderr)[-2500:]
    out["marker"] = kw.read_json(d / "marker.json")
    out["switch"] = (kw.read_json(home / "state.db.v2-migration" / "SWITCH.json") or {}).get("state")
    out["rollback"] = (kw.read_json(home / "state.db.v2-rollback" / "ROLLBACK.json") or {}).get("state")
    out["violations"] = kw.invariant(home)
    out["provider_after_kill"] = kw.provider(home)
    out["kind_after_kill"] = kw.store_kind(home / "state.db")
    inspect = kw.run(home, {"kind": "inspect"})
    try:
        out["inspect"] = json.loads(inspect.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        out["inspect"] = {"error": (inspect.stdout + inspect.stderr)[-1500:]}
    rerun = kw.run(home, _case("rerun", "none", flow=case["flow"]))
    out["rerun_exit"] = rerun.returncode
    out["rerun_tail"] = (rerun.stdout + rerun.stderr)[-2500:]
    out["final"] = _final(home)
    out["seconds"] = [run.seconds, inspect.seconds, rerun.seconds]  # type: ignore[attr-defined]
    out["retired"] = [p.name for p in home.glob("state.db.v2-retired-*/*")]
    if case["flow"] == "reverse" and kw.store_kind(home / "state.db") == "legacy":
        out["reverse_canonical"] = kw.canonical(home / "state.db")
    return out


@pytest.fixture(scope="module")
def results(world) -> dict[str, dict[str, Any]]:
    workers = max(2, min(12, (os.cpu_count() or 4) - 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(lambda c: _run_case(world, c), CASES))
    by_id = {o["case"]["id"]: o for o in outcomes}
    (world["root"] / "RESULTS.json").write_text(json.dumps(by_id, indent=1, default=str))
    return by_id


def test_case_count_and_groups():
    groups = Counter(case["id"].split("-")[0] for case in CASES)
    print(f"kill matrix cases: {len(CASES)} {dict(groups)}")
    assert len({c["id"] for c in CASES}) == len(CASES)
    for group in ("P0", "P1", "P2", "P4", "P5", "P6", "P7", "P8", "rollback", "reverse"):
        assert groups.get(group), group
        assert any(c["signal"] == "INT" for c in CASES if c["id"].startswith(group)), f"no Ctrl-C in {group}"
    for name in [s.name for s in _forward.STEPS]:
        assert {f"P3-{name}-entry", *(f"P3-{name}-vm{n}" for n in VM_STEPS)} <= {c["id"] for c in CASES}


def test_reference_reverse_switches_back(world):
    assert world["reverse"]["exit"] == 0, world["reverse"]["out"]


def test_reference_run_switches(world):
    ref = world["reference"]
    assert ref["exit"] == 0, ref["out"]
    assert ref["all_pass"] is True and ref["provider"] == "sqlite-v2" and ref["kind"] == "v2"
    assert ref["phase"] == "done" and ref["fingerprint"] and ref["backup_sha256"]


@pytest.mark.parametrize("cid", [c["id"] for c in CASES])
def test_kill_case(results, world, cid):
    out = results[cid]
    case = out["case"]
    context = json.dumps({k: out[k] for k in ("exit", "marker", "switch", "rollback", "violations", "inspect",
                                              "rerun_exit")}, default=str)
    expected = (130,) if case["signal"] == "INT" else (-9, 137)
    assert out["exit"] in expected, f"void case (exit {out['exit']}): {out['tail']}"
    assert out["marker"], f"the seam never fired: {out['tail']}"
    assert out["violations"] == [], context
    inspect = out["inspect"]
    renamed = out["switch"] == "replaced" or (out["switch"] == "linked" and out["kind_after_kill"] == "v2")
    if case["flow"] == "forward" and not renamed and out["switch"] != "configured":
        assert out["provider_after_kill"] == "sqlite", context
        assert inspect.get("opened") is True and inspect.get("kind") == "legacy", context
        assert inspect.get("canonical") == world["snapshot"], context
    if renamed and out["provider_after_kill"] == "sqlite":
        assert inspect.get("opened") is False and inspect.get("v2_objects_unchanged") is True, context
    assert out["rerun_exit"] == 0, out["rerun_tail"]
    final = out["final"]
    if case["flow"] == "forward":
        ref = world["reference"]
        assert final["provider"] == "sqlite-v2" and final["kind"] == "v2" and final["all_pass"] is True, final
        assert final["fingerprint"] == ref["fingerprint"], (final, ref["fingerprint"])
        assert final["backup_sha256"] == ref["backup_sha256"]
        assert final["backups"] == 1
    elif case["flow"] == "restore":
        assert final["provider"] == "sqlite" and final["kind"] == "legacy", final
        assert final["state_sha256"] == world["synthetic"]["manifest"]["sha256"]
        assert "state.db" in out["retired"]
    else:
        assert final["provider"] == "sqlite" and final["kind"] == "legacy", final
        assert set(V2_FILES) <= set(out["retired"])
        assert out["reverse_canonical"] == world["reverse"]["canonical"]


def test_invariant_checker_fires(world, tmp_path):
    """The negative control of the checker every case relies on: each planted violation is reported."""
    legacy = kw.copy_home(world["template"], tmp_path / "legacy" / "home")
    assert kw.invariant(legacy) == []
    kw.write_config(legacy, "sqlite-v2")  # the config switched by hand, no checks, legacy file
    assert any("sqlite-v2" in v for v in kw.invariant(legacy))
    switched = kw.copy_home(world["switched"], tmp_path / "switched" / "home")
    assert kw.invariant(switched) == []
    kw.write_config(switched, "sqlite")  # a sqlite-v2 state.db under sqlite outside the replaced window
    assert any("outside the switch's replaced window" in v for v in kw.invariant(switched))
    touched = kw.copy_home(world["switched"], tmp_path / "touched" / "home")
    with open(touched / "projections.db", "ab") as fh:
        fh.write(b"\0" * 4096)  # a sqlite-v2 file that no longer matches the checked fingerprint
    assert any("staged_fingerprint" in v for v in kw.invariant(touched))
    (legacy / "state.db").unlink()
    assert kw.invariant(legacy) == [f"{legacy / 'state.db'} is missing"]
