"""A quick snapshot's label is part of one folder name under ``state-snapshots/``, never a path."""

import json

import pytest

from hermes_cli.backup import create_quick_snapshot, list_quick_snapshots, restore_quick_snapshot


@pytest.fixture
def home(tmp_path):
    home = tmp_path / "alone" / "outer" / "hermes"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("model: before\n", encoding="utf-8")
    return home


@pytest.mark.parametrize("label", ["a/b", "x/../../../leaked", "..\\..\\leaked", "C:\\leaked", "v2: 10/12 <ok>?"])
def test_label_with_path_characters_makes_one_restorable_snapshot(home, label):
    snapshot = create_quick_snapshot(label=label, hermes_home=home)

    assert snapshot and not set(snapshot) & set('/\\:*?"<>|')
    assert [entry.name for entry in (home / "state-snapshots").iterdir()] == [snapshot]
    assert [entry.name for entry in home.parent.iterdir()] == ["hermes"]
    assert [entry.name for entry in home.parent.parent.iterdir()] == ["outer"]
    # The list shows the label as typed.
    assert [(s["id"], s["label"]) for s in list_quick_snapshots(hermes_home=home)] == [(snapshot, label)]
    (home / "config.yaml").write_text("model: after\n", encoding="utf-8")
    assert restore_quick_snapshot(snapshot, hermes_home=home)
    assert (home / "config.yaml").read_text(encoding="utf-8") == "model: before\n"


@pytest.mark.parametrize("label", ["pre-update", "before upgrade", " v1.2 ", "größer"])
def test_ordinary_label_keeps_its_spelling_in_the_id(home, label):
    snapshot = create_quick_snapshot(label=label, hermes_home=home)

    assert snapshot and snapshot.endswith(f"-{label}")
    manifest = home / "state-snapshots" / snapshot / "manifest.json"
    assert json.loads(manifest.read_text(encoding="utf-8"))["label"] == label
