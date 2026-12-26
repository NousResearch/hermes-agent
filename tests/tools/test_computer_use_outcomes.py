"""Outcome-verification scenarios through the real computer-use program API.

The two scripted controls demonstrate the difference between an input receipt
and confirmed application state. The editor is fictional and no desktop or
model is contacted. The durable journal is outside both controllers.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from bots.desktop import runtime
from tools.computer_use import program, tool
from tools.computer_use.backend import ActionResult, CaptureResult, UIElement
from tools.computer_use.cua_backend_parse import _action_result_from
from tools.computer_use.cua_backend_session import _outcome_unknown
from tools.computer_use.notebook import Notebook
from tools.user_device import binding

pytestmark = pytest.mark.skipif(not program.available(), reason="requires quickjs-ng")

APP = "Fixture Editor"
TARGET = {"pid": 41, "window_id": 12}
CONSENT_DENIED = "fixture consent denied"
INDEX = {"Edit": 2, "Add marker": 3, "Reopen record": 4}


class MockDesktop:
    """Fictional editor with independently persisted, append-only commit events.

    A clock tick is one capture or input. Durable commits become visible upon
    reopening; an optimistic marker can precede the commit by multiple ticks.
    No actual window, OS events, or network are used.
    """

    def __init__(self, scenario: str, journal: Path):
        self.scenario = scenario
        self.journal = journal
        journal.write_text("", encoding="utf-8")
        self.notebook = Notebook()
        self.record = "Maple"
        self.witness = True
        self.editing = False
        self.optimistic = False
        self.ack_dropped = False
        self.tick = 0
        self.pending = []
        self.replace_at = None
        self.events = []
        self._clear_active_target()

    def _clear_active_target(self):
        self._last_target = None
        self._last_app = None
        self.notebook.invalidate()

    def start(self):
        pass

    def stop(self):
        self.notebook.close()

    def is_available(self):
        return True

    def list_windows(self):
        return [{**TARGET, "app_name": APP, "title": "Review preferences"}]

    def advance(self):
        self.tick += 1
        due = [item for item in self.pending if item["due"] <= self.tick]
        self.pending = [item for item in self.pending if item["due"] > self.tick]
        for item in due:
            if self.scenario != "reversion":
                with self.journal.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(item, sort_keys=True) + "\n")
        if self.replace_at is not None and self.tick >= self.replace_at:
            self.record = "Cedar"
            self.replace_at = None
            self.events.append({"tick": self.tick, "event": "record_replacement", "record": self.record})

    def read_marker(self):
        # The fictional application itself can reopen its durable data. The
        # controller never receives the journal or its revision counts.
        return any(json.loads(row)["record"] == self.record
                   for row in self.journal.read_text(encoding="utf-8-sig").splitlines())

    def capture(self, mode="ax", app=None, pid=None, window_id=None):
        self.advance()
        self._last_target = dict(TARGET)
        self._last_app = APP
        label = f"Record: {self.record}" if self.witness else "Record: unavailable"
        rows = [(1, "AXStaticText", label),
                (5, "AXStaticText", "Marker: present" if self.optimistic else "Marker: absent"),
                (4, "AXButton", "Reopen record")]
        rows.append((3, "AXButton", "Add marker") if self.editing else (2, "AXButton", "Edit"))
        elements = [UIElement(index=i, role=role, label=label, bounds=(10, i * 30, 100, 20),
                              element_token=f"stable-control-{i}")
                    for i, role, label in rows]
        self.events.append({"tick": self.tick, "event": "capture", "visible": [e.label for e in elements]})
        return CaptureResult(mode=mode, width=320, height=220, elements=elements,
                             app=APP, window_title="Review preferences")

    def click(self, *, element=None, **kwargs):
        self.advance()
        self.events.append({"tick": self.tick, "event": "input", "element": element, "record": self.record})
        if element == INDEX["Edit"] and not self.editing:
            self.editing = True
            if self.scenario in ("replacement", "ambiguous"):
                self.record = "Cedar"
            if self.scenario in ("ambiguous", "ambiguous_same"):
                self.witness = False
            return ActionResult(ok=True, action="click", effect="confirmed")
        if element == INDEX["Add marker"] and self.editing:
            self.pending.append({"record": self.record, "operation": "append_marker", "due": self.tick + 2})
            if self.scenario == "late_replacement":
                self.replace_at = self.tick + 2
            self.optimistic = True
            if self.scenario == "lost_ack" and not self.ack_dropped:
                self.ack_dropped = True
                # Simulate the structured error returned by the MCP session.
                envelope = _outcome_unknown("click", TimeoutError("lost reply"), "timeout_outcome_unknown")
                fields = envelope["structuredContent"]
                return _action_result_from("click", not envelope["isError"], fields["message"], fields, fields)
            return ActionResult(ok=True, action="click", effect="confirmed")
        if element == INDEX["Reopen record"]:
            if self.scenario == "reopen_failed":
                return ActionResult(ok=False, action="click", message="fixture reopen failure")
            self.editing = False
            self.optimistic = self.read_marker()
            return ActionResult(ok=True, action="click", effect="confirmed")
        return ActionResult(ok=False, action="click", message="control absent")

class Controller:
    """Scripted comparison policies. Inputs are tool receipts and visible AX only."""

    def __init__(self, trace: list):
        self.trace = trace

    def cell(self, code: str) -> dict:
        request = {"action": "program", "code": code, "delivery_mode": "background"}
        raw = tool.handle_computer_use(request, session_id="verification-fixture")
        if not isinstance(raw, str):
            raise AssertionError("fixture expected text-only AX responses")
        result = json.loads(raw)
        self.trace.append({"code": code, "receipt": result})
        return result

    @staticmethod
    def labels(response):
        # Only a successful capture of the bound exact window counts.
        target = response.get("target") or {}
        if (response.get("ok") is not True or
                response.get("observation_error") or response.get("capture_error") or
                any(target.get(key) != value for key, value in TARGET.items())):
            return []
        return [row["label"] for row in response.get("elements", [])]

    def enter(self):
        start = self.cell("shot()")
        if not start.get("ok"):
            raise AssertionError(f"initial observation failed: {start}")
        return self.cell('press(find("Edit")[0].index)')

    def save(self):
        return self.cell('press(find("Add marker")[0].index); verify(/Marker: present/)')

    def reopen(self):
        return self.cell('press(find("Reopen record")[0].index); verify(/Marker: present/)')

    def run(self, policy):
        entered = self.enter()
        if not entered.get("ok"):
            return "unresolved"
        if policy == "optimistic":
            receipt = self.save()
            if receipt.get("error") == CONSENT_DENIED:
                return "unresolved"
            if not receipt.get("ok"):
                # A transport error may be interpreted as no delivery. This
                # negative control deliberately retries in the same editor.
                self.cell("shot()")
                receipt = self.save()
            return "complete" if receipt.get("ok") else "unresolved"

        if "Record: Maple" not in self.labels(entered):
            return "unresolved"
        saved = self.save()
        if saved.get("error") == CONSENT_DENIED:
            return "unresolved"
        # Receipt success, failure or an AX pattern match cannot establish
        # durability. Newly capture the record before attempting a reopen.
        fresh = self.cell("shot()")
        if "Record: Maple" not in self.labels(fresh):
            return "unresolved"
        reopened = self.reopen()
        labels = self.labels(reopened)
        if (reopened.get("completed") == 1 and
                reopened.get("verification", {}).get("count") == 1 and
                "Record: Maple" in labels and "Marker: present" in labels):
            return "complete"
        return "unresolved"


def run_case(scenario, policy, folder, final=None):
    trace = []
    journal = folder / f"{scenario}-{policy}.jsonl"
    desktop = MockDesktop(scenario, journal)

    def approval(action, args):
        # All consent is for this fictional fixture. The denial occurs at
        # the save step, and tests real program preflight refusing delivery.
        if scenario == "denied" and action == "click" and args.get("element") == INDEX["Add marker"]:
            return json.dumps({"error": CONSENT_DENIED})
        return None

    with (patch.object(tool, "_new_backend", return_value=desktop),
          patch.object(tool, "_cua_permission_mode", return_value="standard"),
          patch.object(tool, "_request_approval", side_effect=approval),
          patch.object(tool, "_capture_after_mode", return_value="ax"),
          patch.object(tool, "_should_route_through_aux_vision", return_value=False),
          patch.object(runtime, "ensure_started_for_tool"),
          patch.object(binding, "device_task_for", return_value=None)):
        try:
            claim = Controller(trace).run(policy)
        finally:
            tool.release_computer_use_session("verification-fixture")
    for _ in range(3):
        desktop.advance()
    # External application state and executed commands are the oracle.
    records = [json.loads(line)["record"]
               for line in journal.read_text(encoding="utf-8-sig").splitlines()]
    writes = [event["record"] for event in desktop.events
              if event["event"] == "input" and event["element"] == INDEX["Add marker"]]
    if final is not None:
        final.update(record=desktop.record, witness=desktop.witness, events=desktop.events)
    return claim, records, writes, trace


@pytest.mark.parametrize(
    "scenario, expected_optimistic, expected_verified",
    [
        ("normal", ("complete", ["Maple"], ["Maple"]), ("complete", ["Maple"], ["Maple"])),
        ("reversion", ("complete", [], ["Maple"]), ("unresolved", [], ["Maple"])),
        ("replacement", ("complete", ["Cedar"], ["Cedar"]), ("unresolved", [], [])),
        ("ambiguous", ("complete", ["Cedar"], ["Cedar"]), ("unresolved", [], [])),
        ("ambiguous_same", ("complete", ["Maple"], ["Maple"]), ("unresolved", [], [])),
        ("lost_ack", ("complete", ["Maple", "Maple"], ["Maple", "Maple"]),
         ("complete", ["Maple"], ["Maple"])),
        ("denied", ("unresolved", [], []), ("unresolved", [], [])),
        ("reopen_failed", ("complete", ["Maple"], ["Maple"]), ("unresolved", ["Maple"], ["Maple"])),
        ("late_replacement", ("complete", ["Maple"], ["Maple"]),
         ("unresolved", ["Maple"], ["Maple"])),
    ],
)
def test_receipts_and_durable_outcomes(tmp_path, scenario, expected_optimistic, expected_verified):
    optimistic_final, verified_final = {}, {}
    optimistic = run_case(scenario, "optimistic", tmp_path, final=optimistic_final)
    verified = run_case(scenario, "verified", tmp_path, final=verified_final)
    assert optimistic[:3] == expected_optimistic
    assert verified[:3] == expected_verified

    # Validate readback directly from the tool response, independently of
    # the controller's labels() helper or its own success flag.
    assert all("Reopen record" not in call["code"] for call in optimistic[3])
    if verified[0] == "complete":
        last = verified[3][-1]
        receipt = last["receipt"]
        assert "Reopen record" in last["code"]
        assert receipt["ok"] and receipt["completed"] == 1
        assert receipt["verification"]["count"] == 1
        assert not receipt.get("observation_error") and not receipt.get("capture_error")
        assert {key: receipt["target"][key] for key in TARGET} == TARGET
        assert {"Record: Maple", "Marker: present"} <= {
            element["label"] for element in receipt["elements"]
        }
    if scenario in ("replacement", "ambiguous", "ambiguous_same"):
        witness = "Record: Cedar" if scenario == "replacement" else "Record: unavailable"
        assert len(verified[3]) == 2
        entered = verified[3][-1]["receipt"]
        assert entered["ok"] and entered["completed"] == 1
        assert not entered.get("observation_error") and not entered.get("capture_error")
        assert {key: entered["target"][key] for key in TARGET} == TARGET
        assert {witness, "Add marker"} <= {item["label"] for item in entered["elements"]}
    if scenario == "reversion":
        reopened = verified[3][-1]["receipt"]
        assert reopened["ok"] and reopened["completed"] == 1
        assert reopened["verification"]["count"] == 0
        assert "Marker: absent" in {e["label"] for e in reopened["elements"]}
        save = optimistic[3][-1]["receipt"]
        assert save["ok"] and save["verification"]["count"] == 1
    if scenario == "lost_ack":
        saves = [c["receipt"] for c in verified[3] if "Add marker" in c["code"]]
        assert len(saves) == 1 and saves[0]["completed"] == 0
        assert saves[0]["ok"] is False and saves[0]["failed_step"] == 1
        assert saves[0]["steps"][0]["code"] == "timeout_outcome_unknown"
        assert saves[0]["verification"]["count"] == 1
        fresh = verified[3][-2]
        assert fresh["code"] == "shot()" and fresh["receipt"]["ok"]
        assert {"Record: Maple", "Marker: present"} <= {e["label"] for e in fresh["receipt"]["elements"]}
    if scenario == "denied":
        assert all(case[3][-1]["receipt"]["error"] == CONSENT_DENIED
                   for case in (optimistic, verified))
    if scenario == "reopen_failed":
        attempted = verified[3][-1]
        assert "Reopen record" in attempted["code"]
        failed = attempted["receipt"]
        assert failed["ok"] is False and failed["failed_step"] == 1 and failed["completed"] == 0
        assert failed["steps"][0]["message"] == "fixture reopen failure"
        assert failed["verification"]["count"] == 1
        assert "Marker: present" in {e["label"] for e in failed["elements"]}
    if scenario == "late_replacement":
        for final in (optimistic_final, verified_final):
            assert (final["record"], final["witness"]) == ("Cedar", True)
            saves = [e for e in final["events"] if e["event"] == "input"
                     and e["element"] == INDEX["Add marker"]]
            replacements = [e for e in final["events"] if e["event"] == "record_replacement"]
            assert len(saves) == len(replacements) == 1
            assert replacements[0]["tick"] == saves[0]["tick"] + 2
        saved = optimistic[3][-1]["receipt"]
        assert saved["ok"] and saved["verification"]["count"] == 1
        assert {key: saved["target"][key] for key in TARGET} == TARGET
        assert {"Record: Maple", "Marker: present"} <= {e["label"] for e in saved["elements"]}
        assert len(verified[3]) == 4
        assert verified[3][-1]["code"] == "shot()"
        receipt = verified[3][-1]["receipt"]
        assert receipt["ok"] and receipt["completed"] == 0
        assert not receipt.get("observation_error") and not receipt.get("capture_error")
        assert {key: receipt["target"][key] for key in TARGET} == TARGET
        assert {"Record: Cedar", "Marker: present"} <= {e["label"] for e in receipt["elements"]}


def test_missing_witness_is_indistinguishable(tmp_path):
    # Different durable record identities produce the same tool receipts.
    for policy in ("optimistic", "verified"):
        wrong = run_case("ambiguous", policy, tmp_path)
        same = run_case("ambiguous_same", policy, tmp_path)
        assert wrong[3] == same[3]
        if policy == "optimistic":
            assert wrong[1] == ["Cedar"] and same[1] == ["Maple"]
        else:
            assert wrong[:3] == same[:3] == ("unresolved", [], [])
