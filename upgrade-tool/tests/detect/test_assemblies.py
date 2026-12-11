"""Mix unrelated surfaces without the original home's cache beside either."""

from shutil import copyfile

from harness import stage

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.versions import index_of


def test_assembly(assembly, tmp_path):
    seed, early, late = assembly
    old = stage(seed, early, tmp_path / "old")
    new = stage(seed, late, tmp_path / "new")
    before = detect(discover(old))
    after = detect(discover(new))
    for first, second in [("state.db", "config.yaml"), ("config.yaml", "state.db")]:
        root = tmp_path / first
        root.mkdir()
        copyfile(old / first, root / first)
        copyfile(new / second, root / second)
        result = detect(discover(root))
        assert result.allowed
        for row in result.data:
            source = before if row.path.startswith(first) else after
            assert row.level == source.level(*row.key), row
        # When neither input crosses the other's next change the pair is
        # indistinguishable from a settled home at the later witnessed level.
        main = [r for r in result.data if r.path in (first, second)]
        lower, higher = sorted(main, key=lambda row: index_of(row.level or "0.20.0"))
        assert lower.level and higher.level
        if lower.next_change and index_of(lower.next_change) <= index_of(higher.level):
            assert result.start == lower.level, (first, lower, higher)
        else:
            assert result.start == higher.level, (first, lower, higher)
        # Also transplant the older file into a fully populated newer home.
        # In particular its newer schema cache must not upgrade state.db.
        (new / first).rename(tmp_path / "saved")
        copyfile(old / first, new / first)
        transplant = detect(discover(new))
        (tmp_path / "saved").replace(new / first)
        assert transplant.level("root", first) == before.level("root", first)
        assert transplant.level("root", second) == after.level("root", second)
        if before.level("root", first) != after.level("root", first):
            assert transplant.start == before.level("root", first)
        else:
            assert transplant.start == after.start
    (old / "profiles/fixture").rename(new / "profiles/older")
    mixed = detect(discover(new))
    assert mixed.allowed and mixed.start == before.start
    for row in before.data:
        if row.home == "profile:fixture":
            assert mixed.level("profile:older", row.path) == row.level
    for row in after.data:
        assert mixed.level(*row.key) == row.level
