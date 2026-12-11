"""The runner parent's backstop for a Hermes home seeded inside the checkout
(``scripts/run_tests/checkout_homes.py``)."""

from __future__ import annotations

import subprocess

from scripts.run_tests import checkout_homes as homes


def _checkout(tmp_path):
    root = tmp_path / "checkout"  # the fixture's own Hermes home sits in tmp_path itself
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text("tmp/\nprofiles/\n")
    return root


def _seed(root, *rels):
    for rel in rels:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")


def test_a_run_that_seeds_homes_reports_and_removes_only_those(monkeypatch, tmp_path):
    monkeypatch.setenv(homes._OWNER_ENV, "")  # unowned, and restored afterwards
    root = _checkout(tmp_path)
    _seed(root, "kept/SOUL.md")  # there before the run: not this run's doing, left alone
    before = homes.checkout_souls(root)
    assert before == {"kept/SOUL.md"}
    seeded = ("tmp/SOUL.md", "profiles/fixture/SOUL.md", "test home/SOUL.md", "SOUL.md")
    _seed(root, *seeded)  # ignored dirs and a path with a space are seen too

    assert homes.remove_seeded_homes(root, before) == sorted(seeded)
    assert not any((root / rel).exists() for rel in seeded)
    assert (root / "kept/SOUL.md").exists()
    assert homes.remove_seeded_homes(root, before) == []


def test_a_runner_started_by_a_test_leaves_the_check_to_the_outer_run(monkeypatch, tmp_path):
    monkeypatch.setenv(homes._OWNER_ENV, "")  # unowned, and restored afterwards
    root = _checkout(tmp_path)
    assert homes.checkout_souls(root) == set()  # the outer runner owns it from here
    _seed(root, "zz/SOUL.md")
    nested = homes.checkout_souls(root)
    assert nested is None
    assert homes.remove_seeded_homes(root, nested) == [] and (root / "zz/SOUL.md").exists()


def test_a_snapshot_git_could_not_take_never_deletes_what_was_there(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(homes._OWNER_ENV, "")
    before = homes.checkout_souls(tmp_path / "not-a-checkout")  # git cannot list it
    assert before is None and "check is off" in capsys.readouterr().err
    root = _checkout(tmp_path)
    _seed(root, "kept/SOUL.md")
    assert homes.remove_seeded_homes(root, before) == [] and (root / "kept/SOUL.md").exists()


def test_a_listing_git_could_not_take_after_the_run_is_warned(tmp_path, capsys):
    assert homes.remove_seeded_homes(tmp_path / "not-a-checkout", set()) == []
    assert "did not run" in capsys.readouterr().err
