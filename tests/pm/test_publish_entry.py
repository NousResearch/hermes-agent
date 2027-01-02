"""Publication behavior: held entries and carry-over of user-installed content."""

from pathlib import Path

import pytest

from pm import install
from pm.lock import Facts
from pm.store import Store, tree_digest


class _VerifiedPackage:
    name = "tool"

    def verify(self, entry, target):
        return None if (entry / "bin/tool").is_file() else "tool is missing"


def _write_entry(path: Path, contents: bytes = b"tool") -> None:
    (path / "bin").mkdir(parents=True)
    (path / "bin/tool").write_bytes(contents)


def _hold_entry_rename(monkeypatch, entry, previous) -> None:
    real_rename = Path.rename

    def held_entry_rename(self, destination):
        if self == entry and destination == previous:
            raise PermissionError("live entry is held")
        return real_rename(self, destination)

    monkeypatch.setattr(install, "retry_held", lambda operation: operation())
    monkeypatch.setattr(Path, "rename", held_entry_rename)


def test_publish_keeps_a_byte_identical_held_entry(tmp_path, monkeypatch):
    """Regression for #139088: an unchanged live entry need not be republished."""
    store = Store(tmp_path / "store")
    entry, previous, staged = (store.entry("tool-1"), store.entry(".previous-tool-1"),
                               tmp_path / "staged")
    _write_entry(entry)
    _write_entry(staged)
    _hold_entry_rename(monkeypatch, entry, previous)

    with install._publish_entry(_VerifiedPackage(), store, staged, entry, previous, "target"):
        pass

    assert (entry / "bin/tool").read_bytes() == b"tool"
    assert not previous.exists()


def test_publish_raises_when_a_held_entry_differs_from_staged_bytes(tmp_path, monkeypatch):
    """A held entry remains an error unless it is exactly the staged replacement."""
    store = Store(tmp_path / "store")
    entry, previous, staged = (store.entry("tool-1"), store.entry(".previous-tool-1"),
                               tmp_path / "staged")
    _write_entry(entry)
    _write_entry(staged, b"replacement")
    _hold_entry_rename(monkeypatch, entry, previous)

    with pytest.raises(PermissionError, match="live entry is held"):
        with install._publish_entry(_VerifiedPackage(), store, staged, entry, previous, "target"):
            pass


def _store(tmp_path) -> Store:
    store = Store(tmp_path / "store")
    store.root.mkdir(parents=True, exist_ok=True)
    return store


def _recorded_facts(store: Store, entry: Path, package=_VerifiedPackage(), version="1") -> Facts:
    """The fact row a republish's carry-over looks for: a realized entry whose
    recorded digest still matches its bytes."""
    facts = Facts(store.root / "facts.json")
    facts.record(package.name, version, entry.name, {}, store.root, digest=tree_digest(entry))
    return Facts(store.root / "facts.json")


def _user_addition(entry: Path) -> None:
    """Files a user installed into the managed tree (e.g. an npm global
    package under lib/node_modules) plus the bin symlink pointing at them."""
    addition = entry / "lib/node_modules/fakepkg"
    addition.mkdir(parents=True)
    (addition / "index.js").write_text("user install", encoding="utf-8")
    (entry / "bin/fakepkg").symlink_to("../lib/node_modules/fakepkg/index.js")


def _stale_recorded_facts(store: Store, entry: Path, package=_VerifiedPackage(), version="1") -> Facts:
    """A realized entry that then gains user content: the bytes no longer match
    the recorded digest, which is what marks carry-over territory (finding D)."""
    facts = Facts(store.root / "facts.json")
    facts.record(package.name, version, entry.name, {}, store.root, digest=tree_digest(entry))
    _user_addition(entry)
    return Facts(store.root / "facts.json")


def test_publish_preserves_untracked_nested_content_across_republish(tmp_path):
    """Regression for #162474: a republish must not delete user-installed files
    that are absent from the fresh tarball, and the republished fact must vouch
    for the carried tree — a digest recorded before the carry-over would make
    every later update republish the entry again."""
    store = _store(tmp_path)
    entry, previous, staged = (store.entry("tool-1"), store.entry(".previous-tool-1"),
                               tmp_path / "staged")
    _write_entry(entry)
    _write_entry(staged)
    facts = _stale_recorded_facts(store, entry)

    with install._publish_entry(_VerifiedPackage(), store, staged, entry, previous, "target"):
        assert install._carry_over_untracked(facts, _VerifiedPackage(), entry, previous)
        facts.record("tool", "1", entry.name, {}, store.root, digest=tree_digest(entry))

    assert not previous.exists()
    assert (entry / "bin/tool").read_bytes() == b"tool"
    assert (entry / "lib/node_modules/fakepkg/index.js").read_text(encoding="utf-8") == "user install"
    assert (entry / "bin/fakepkg").is_symlink()
    assert (entry / "bin/fakepkg").resolve() == (entry / "lib/node_modules/fakepkg/index.js")
    assert facts.get("tool")["digest"] == tree_digest(entry)


def test_carry_over_leaves_the_old_entry_complete_for_rollback(tmp_path):
    """A carry copies instead of moving: a failed republish still finds the
    user's files in the entry it restores."""
    store = _store(tmp_path)
    entry, previous = (store.entry("tool-1"), store.entry(".previous-tool-1"))
    _write_entry(entry)
    facts = _stale_recorded_facts(store, entry)
    entry.rename(previous)

    assert install._carry_over_untracked(facts, _VerifiedPackage(), entry, previous)

    assert (previous / "lib/node_modules/fakepkg/index.js").read_text(encoding="utf-8") == "user install"
    assert (entry / "lib/node_modules/fakepkg/index.js").read_text(encoding="utf-8") == "user install"


def test_carry_over_skips_unproven_entries_and_fresh_tarballs(tmp_path):
    """Finding D: a pruned archive's removed files are not user content. Carry
    over only for an entry with a fact row whose digest no longer matches; an
    unproven directory and a still-matching entry are replaced wholesale."""
    store = _store(tmp_path)
    staged = tmp_path / "staged"
    _write_entry(staged)
    second_staged = tmp_path / "staged-2"
    _write_entry(second_staged)
    third_staged = tmp_path / "staged-3"
    _write_entry(third_staged)
    fourth_staged = tmp_path / "staged-4"
    _write_entry(fourth_staged)

    unproven = store.entry("tool-unproven")
    _write_entry(unproven)
    _user_addition(unproven)
    previous = store.entry(".previous-tool-unproven")
    unproven.rename(previous)
    store.publish(second_staged, "tool-unproven")
    assert not install._carry_over_untracked(Facts(store.root / "facts.json"),
                                             _VerifiedPackage(), store.entry("tool-unproven"), previous)
    assert not (store.entry("tool-unproven") / "lib/node_modules/fakepkg/index.js").exists()

    current = store.entry("tool-current")
    _write_entry(current)
    facts = _recorded_facts(store, current)
    previous = store.entry(".previous-tool-current")
    current.rename(previous)
    store.publish(third_staged, "tool-current")
    assert not install._carry_over_untracked(facts, _VerifiedPackage(),
                                             store.entry("tool-current"), previous)
    assert not (store.entry("tool-current") / "lib/node_modules/fakepkg/index.js").exists()

    carried = store.entry("tool-carried")
    _write_entry(carried)
    facts = _stale_recorded_facts(store, carried)
    previous = store.entry(".previous-tool-carried")
    carried.rename(previous)
    store.publish(fourth_staged, "tool-carried")
    assert install._carry_over_untracked(facts, _VerifiedPackage(),
                                         store.entry("tool-carried"), previous)
    assert (store.entry("tool-carried") / "lib/node_modules/fakepkg/index.js").read_text(
        encoding="utf-8") == "user install"


def test_carry_over_does_not_follow_directory_symlinks(tmp_path):
    """Finding E: a directory symlink under lib/node_modules points outside the
    store; carry-over copies the link itself and never the files it targets."""
    store = _store(tmp_path)
    entry, previous = (store.entry("tool-1"), store.entry(".previous-tool-1"))
    _write_entry(entry)
    (entry / "lib/node_modules").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside the store", encoding="utf-8")
    (entry / "lib/node_modules/shared").symlink_to(outside, target_is_directory=True)
    facts = _recorded_facts(store, entry)
    (entry / "user-note.txt").write_text("user content", encoding="utf-8")
    entry.rename(previous)

    assert install._carry_over_untracked(facts, _VerifiedPackage(), entry, previous)

    copied = entry / "lib/node_modules/shared"
    assert copied.is_symlink()
    assert (copied / "secret.txt").read_text(encoding="utf-8") == "outside the store"
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "outside the store"


def test_carry_over_skips_stages_and_file_shaped_entries(tmp_path):
    """Findings A and D: a stage has no fact row, and a file-shaped old entry
    (the repair case) must not crash carry-over."""
    store = _store(tmp_path)
    entry = store.entry("tool-1")
    previous = store.entry(".previous-tool-1")
    entry.write_bytes(b"not a directory")
    assert not install._carry_over_untracked(None, _VerifiedPackage(), entry, previous)
    assert not install._carry_over_untracked(Facts(store.root / "facts.json"),
                                             _VerifiedPackage(), entry, previous)
    assert entry.is_file()
