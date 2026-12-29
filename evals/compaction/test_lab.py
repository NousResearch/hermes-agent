"""Exercise the filesystem boundary, including two agents using the same id."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from evals.compaction.lab import save, verify


@pytest.fixture
def inputs(tmp_path):
    note = tmp_path / "note.md"
    note.write_text("No improvement.")
    card = tmp_path / "scorecard.json"
    card.write_text("[]")
    return tmp_path / "Findings", note, card


def test_publish_only_selected_evidence_and_reopen(inputs):
    root, note, card = inputs
    (note.parent / "transcript.json").write_text("private")
    entry = save(root, "control", note, [card])
    card.unlink()
    assert verify(root) == [entry / "finding.md"]
    assert list((entry / "evidence").iterdir()) == [entry / "evidence" / card.name]
    (root / ".pending-interrupted").mkdir()
    (root / ".DS_Store").touch()
    (root / "note.md~").touch()
    assert verify(root)[0].read_text() == note.read_text()


def test_save_without_site_packages(inputs):
    root, note, card = inputs
    subprocess.run(
        [sys.executable, "-S", "-m", "evals.compaction.lab", str(root.parent),
         "save", "offline", str(note), str(card)],
        cwd=Path(__file__).resolve().parents[2], env={}, check=True, timeout=30,
    )
    assert verify(root) == [root / "offline" / "finding.md"]


def test_one_complete_winner(inputs):
    root, note, card = inputs
    start = Barrier(2)

    def publish(source):
        start.wait(timeout=10)
        try:
            save(root, "same", source, [source])
        except FileExistsError:
            return None
        return source

    with ThreadPoolExecutor(2) as pool:
        winners = list(filter(None, pool.map(publish, [note, card])))
    winner, = winners
    stored, = verify(root)
    assert stored.read_bytes() == winner.read_bytes()
    assert (stored.parent / "evidence" / winner.name).read_bytes() == winner.read_bytes()


@pytest.mark.parametrize("name", ["../escape", ".pending-x", "", "/absolute"])
def test_reject_unsafe_names(inputs, name):
    root, note, card = inputs
    with pytest.raises(ValueError):
        save(root, name, note, [card])
    assert not root.exists()


def test_failed_copy_is_not_a_finding_and_id_can_be_retried(inputs):
    root, note, card = inputs
    with pytest.raises(FileExistsError):
        save(root, "trial", note, [card, card])
    assert not list(root.iterdir())
    save(root, "trial", note, [card])
    assert len(verify(root)) == 1


@pytest.mark.parametrize("damage", ["change", "delete", "add", "link"])
def test_damage_is_not_silently_accepted(inputs, damage):
    root, note, card = inputs
    entry = save(root, "baseline", note, [card])
    copy = entry / "evidence" / card.name
    if damage == "change":
        (entry / "finding.md").write_text("Changed")
    elif damage == "delete":
        copy.unlink()
    elif damage == "add":
        (copy.parent / "extra").touch()
    else:
        copy.unlink()
        copy.symlink_to(card)
    with pytest.raises(ValueError):
        verify(root)
