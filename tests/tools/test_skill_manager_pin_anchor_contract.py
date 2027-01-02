"""Frozen contract: origin/main's pin staged targets coexists with the staging anchor.

Frozen before the merge of origin/main into feat/skills-staging-anchor (card T1). After the merge
``pin_staged_targets`` runs before ``_stage_write_with_anchor``: a staged write must carry both
the version pins (``payload["replaces"]``) and the anchor (``record["anchor"]``), a newer direct
edit must still refuse the replay, an anchor capture failure must still stage with pins, and the
upstream follow-up rewrite must keep the anchor. Five scenarios:

- K1: a staged patch records pins for probe/SKILL.md and a schema 1 anchor targeting probe;
- K2: a direct edit after staging refuses the replay, keeps the disk edit and the pending record;
- K3: a two-patch batch on probe carries the default name, one pin per operation, a single target;
- K4: a failing anchor capture still stages the write, without anchor, with its pins;
- K5: approving a patch rewrites a following edit's pin version and keeps its anchor.

Only public keys and wire values are asserted; no source reading, no internal helper as oracle.
"""

import json

import pytest

import agent.skill_utils as su
from approval import write_approval as wa
from tools import skill_manager_tool as smt

SKILL_MD = (
    "---\nname: probe\ndescription: Use when testing the pin anchor contract.\n---\n"
    "# Probe\n\nStep 1.\n"
)


@pytest.fixture
def probe_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "skills").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    su._external_dirs_cache_clear()
    yield home
    su._external_dirs_cache_clear()


@pytest.fixture
def probe_skill(probe_home):
    out = _skill_manage(action="create", name="probe", content=SKILL_MD)
    assert out.get("success") is True, f"creating the probe skill must succeed: {out}"
    (probe_home / "config.yaml").write_text(
        "skills:\n  write_approval: true\n", encoding="utf-8")
    return probe_home / "skills" / "probe"


def _skill_manage(**kwargs):
    return json.loads(smt.skill_manage(**kwargs))


def _stage_patch():
    out = _skill_manage(action="patch", name="probe", old_string="Step 1.", new_string="Step 2.")
    assert out.get("staged") is True, f"the patch must stage while the gate is open: {out}"
    pending_id = out.get("pending_id")
    assert pending_id, f"a staged write must carry a pending_id: {out}"
    record = wa.get_pending("skills", pending_id)
    assert record is not None, f"the pending record for {pending_id!r} must exist on disk"
    return out, record


# --- K1 ----------------------------------------------------------------------

def test_k1_staged_patch_carries_pins_and_anchor(probe_home, probe_skill):
    # Étant donné la skill probe et la porte ouverte ; quand un patch de SKILL.md est proposé ; alors l'enregistrement porte replaces et anchor.
    _out, record = _stage_patch()
    payload = record["payload"]
    replaces = payload.get("replaces")
    assert isinstance(replaces, list) and replaces, (
        f"a staged patch must pin its targets in payload['replaces']: {payload}")
    assert any(pin.get("name") == "probe" and pin.get("file") == "SKILL.md" for pin in replaces), (
        f"the pins must include probe/SKILL.md, got {replaces}")
    anchor = record.get("anchor")
    assert isinstance(anchor, dict) and anchor.get("schema") == 1, (
        f"the staged record must carry a schema 1 anchor: {record}")
    assert "probe" in anchor.get("targets", {}), (
        f"the anchor must carry a target for probe: {anchor}")


# --- K2 ----------------------------------------------------------------------

def test_k2_direct_edit_refuses_the_replay(probe_home, probe_skill):
    # Étant donné un patch proposé ; quand SKILL.md est modifié directement puis apply_skill_pending appelé ; alors success False, message attendu, disque et enregistrement intacts.
    _out, record = _stage_patch()
    path = probe_skill / "SKILL.md"
    before = path.read_text(encoding="utf-8")
    direct = before.replace("Step 1.", "Direct edit.")
    assert direct != before, "the direct edit fixture must change the staged file"
    path.write_text(direct, encoding="utf-8")

    result = json.loads(smt.apply_skill_pending(record["payload"], origin=record["origin"]))
    assert result.get("success") is False, (
        f"a direct edit made after staging must refuse the replay: {result}")
    assert "changed after this write was proposed" in result.get("error", ""), (
        f"the refusal must explain the newer edit, got {result}")
    assert path.read_text(encoding="utf-8") == direct, (
        "the disk must keep the direct edit after the refused replay")
    assert wa.get_pending("skills", record["id"]) is not None, (
        "the refused record must stay pending for rejection or a fresh proposal")


# --- K3 ----------------------------------------------------------------------

def test_k3_batch_carries_default_name_pins_and_single_anchor_target(probe_home, probe_skill):
    # Étant donné un lot de deux patch sur probe avec default_name ; quand il est proposé ; alors payload["name"], deux pins et une seule cible d'ancre.
    out = _skill_manage(action="batch", name="probe", operations=[
        {"action": "patch", "old_string": "Step 1.", "new_string": "Step 2."},
        {"action": "patch", "old_string": "Step 2.", "new_string": "Step 3."},
    ])
    assert out.get("staged") is True, f"the batch must stage while the gate is open: {out}"
    record = wa.get_pending("skills", out["pending_id"])
    assert record is not None, f"the pending batch record for {out['pending_id']!r} must exist"
    payload = record["payload"]
    assert payload.get("name") == "probe", (
        f"the staged batch payload must keep the default name 'probe': {payload}")
    replaces = payload.get("replaces")
    assert isinstance(replaces, list) and len(replaces) == 2, (
        f"a two-operation batch must pin one entry per operation: {payload}")
    assert all(pin.get("name") == "probe" and pin.get("file") == "SKILL.md" for pin in replaces), (
        f"each pin must target probe/SKILL.md: {replaces}")
    anchor = record.get("anchor")
    assert isinstance(anchor, dict) and anchor.get("schema") == 1, (
        f"the staged batch must carry a schema 1 anchor: {record}")
    assert list(anchor.get("targets", {})) == ["probe"], (
        f"two operations on the same skill must collapse to one anchor target: {anchor}")


# --- K4 ----------------------------------------------------------------------

def test_k4_capture_failure_still_stages_with_pins(probe_home, probe_skill, monkeypatch):
    # Étant donné _skill_anchor_specs qui lève ; quand un patch est proposé ; alors staged True, pas de clé anchor, replaces présent.
    def boom(_payload):
        raise RuntimeError("capture impossible")

    monkeypatch.setattr(smt, "_skill_anchor_specs", boom)
    out, record = _stage_patch()
    assert out.get("staged") is True, (
        f"a failed anchor capture must never stop staging: {out}")
    assert "anchor" not in record, (
        f"a failed capture must leave the record without an anchor field: {record}")
    replaces = record["payload"].get("replaces")
    assert isinstance(replaces, list) and replaces, (
        f"the pins must survive a failed anchor capture: {record['payload']}")


# --- K5 ----------------------------------------------------------------------

def test_k5_approval_rewrites_following_edit_pin_and_keeps_anchor(probe_home, probe_skill):
    # Étant donné un patch puis un edit en attente sur probe ; quand le patch est approuvé puis l'edit relu ; alors l'ancre est inchangée et la version épinglée a changé.
    _first_out, first = _stage_patch()
    second_content = SKILL_MD.replace("Step 1.", "Full rewrite.")
    second_out = _skill_manage(action="edit", name="probe", content=second_content)
    assert second_out.get("staged") is True, f"the edit must stage: {second_out}"
    second = wa.get_pending("skills", second_out["pending_id"])
    assert second is not None, f"the pending edit record for {second_out['pending_id']!r} must exist"
    replaces = second["payload"].get("replaces")
    assert isinstance(replaces, list) and replaces, (
        f"the pending edit must pin its target in payload['replaces']: {second['payload']}")
    anchor_before = second.get("anchor")
    assert isinstance(anchor_before, dict) and anchor_before.get("schema") == 1, (
        f"the pending edit must carry a schema 1 anchor: {second}")
    version_before = replaces[0]["version"]

    approved = json.loads(smt.apply_skill_pending(first["payload"], origin=first["origin"]))
    assert approved.get("success") is True, f"approving the first patch must succeed: {approved}"

    reread = wa.get_pending("skills", second["id"])
    assert reread is not None, "the second pending record must still exist after the approval"
    assert reread.get("anchor") == anchor_before, (
        f"the follow-up rewrite must keep the anchor intact: {reread}")
    reread_replaces = reread["payload"].get("replaces")
    assert isinstance(reread_replaces, list) and reread_replaces, (
        f"the follow-up rewrite must keep the pins: {reread['payload']}")
    assert reread_replaces[0]["version"] != version_before, (
        f"approving the first write must move the second pin version away from "
        f"{version_before!r}: {reread_replaces}")
