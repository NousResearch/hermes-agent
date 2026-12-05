"""scripts/ci/catalog_trusted_tier_approval.py: which tier changes need a named approval, and whose counts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "ci"))

import catalog_trusted_tier_approval as gate

ENTRY = 'name: {name}\nrepo: https://github.com/o/{name}\nsha: "{sha}"\n'


def _commit(repo: Path, files: dict[str, str | None]) -> None:
    for name, body in files.items():
        path = repo / "plugin-catalog" / name
        if body is None:
            path.unlink()
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(body, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
                   cwd=repo, check=True)


def test_only_moves_onto_a_trusted_tier_are_gated(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    _commit(tmp_path, {
        "kept.yaml": ENTRY.format(name="kept", sha="a" * 40) + "tier: verified\n",
        "promoted.yaml": ENTRY.format(name="promoted", sha="a" * 40),
        "renamed.yaml": ENTRY.format(name="renamed", sha="a" * 40) + "tier: official\n",
        "plain.yaml": ENTRY.format(name="plain", sha="a" * 40),
    })
    _commit(tmp_path, {
        "kept.yaml": ENTRY.format(name="kept", sha="b" * 40) + "tier: verified\n",  # pin bump only
        "promoted.yaml": ENTRY.format(name="promoted", sha="a" * 40) + 'tier: "verified"\n',
        "renamed.yaml": None,
        "moved.yaml": ENTRY.format(name="renamed", sha="a" * 40) + "tier: official\n",
        "plain.yaml": ENTRY.format(name="plain", sha="b" * 40) + "tier: community\n",
        "added.yaml": ENTRY.format(name="added", sha="a" * 40) + "tier: verified\n",
        "broken.yaml": "tier: [verified\n",
    })
    monkeypatch.chdir(tmp_path)

    assert gate.gated_entries() == [
        "plugin-catalog/added.yaml: new entry -> verified",
        "plugin-catalog/broken.yaml: new entry -> <unreadable>",
        "plugin-catalog/moved.yaml: new entry -> official",
        "plugin-catalog/promoted.yaml: community -> verified",
    ]


def test_only_a_named_approvers_standing_approval_counts():
    teknium, mark, other = ({"id": 127238744}, {"id": 274530371}, {"id": 1})

    def review(user, state):
        return {"user": user, "state": state}

    assert gate.approved_by([review(other, "APPROVED"), review(None, "APPROVED")]) == []
    # A later comment leaves the approval standing; a later dismissal or change request voids it.
    assert gate.approved_by([review(teknium, "APPROVED"), review(teknium, "COMMENTED")]) == ["teknium1"]
    assert gate.approved_by([review(teknium, "APPROVED"), review(teknium, "DISMISSED"),
                             review(mark, "APPROVED"), review(mark, "CHANGES_REQUESTED")]) == []
    assert gate.approved_by([review(mark, "CHANGES_REQUESTED"), review(mark, "APPROVED")]) == [
        "unsupportedpastels"]
