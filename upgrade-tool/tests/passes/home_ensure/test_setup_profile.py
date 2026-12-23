"""setup-adopt and returning-user on hand-built installations.

setup-adopt: v2026.9.24 hermes_cli/setup_profile.py:52-78, hermes_cli/profiles.py:575-584,811-892,
926-966; the Desktop gate v2026.9.24 apps/desktop/electron/guest-onboarding.ts:16-21.
returning-user: v0.21.6 hermes_cli/setup_profile.py:146-188, agent/onboarding.py:226-252; the gate
v0.21.6 apps/desktop/electron/guest-onboarding.ts:1-22.
"""

import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import pytest
import yaml
from home_common import apply, crash_after_intent, machine

from hermes_upgrade.engine import staging
from hermes_upgrade.engine.home import View

GUIDED = {"HERMES_GUEST_ONBOARDING": "1"}


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def install(tmp_path: Path, *profiles: str) -> Path:
    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("model: x\n")
    for name in profiles:
        (root / "profiles" / name).mkdir(parents=True)
        (root / "profiles" / name / "config.yaml").write_text("model: x\n")
    return root


def meta(root: Path, name: str, text: str) -> Path:
    path = root / "profiles" / name / "profile.yaml"
    path.write_text(text)
    path.chmod(0o640)
    return path


def test_stock_desktop_start_adopts_nothing(tmp_path):
    root = install(tmp_path, "hermes-setup")
    path = meta(root, "hermes-setup", "description: x\n")
    for env in ({}, {"HERMES_GUEST_ONBOARDING": "true"}):  # the backend reads exactly "1"
        assert apply(root, "0.21.5", "setup-adopt", machine(env=env))[0] == [True]
    assert path.read_text() == "description: x\n"


def test_guided_start_adopts_the_named_profile(tmp_path):
    root = install(tmp_path, "hermes-setup", "work")
    path = meta(root, "hermes-setup", "description: Where Hermes met you\npinned: [a, b]\n")
    apply(root, "0.21.5", "setup-adopt", machine(env=GUIDED))
    # write_profile_meta: yaml.safe_load, set role, atomic_yaml_write (IndentDumper, insertion order).
    assert path.read_text() == "description: Where Hermes met you\npinned:\n  - a\n  - b\nrole: setup\n"
    assert mode(path) == 0o640  # an existing file keeps its mode
    assert apply(root, "0.21.5", "setup-adopt", machine(env=GUIDED))[0] == [True]


@pytest.mark.parametrize("holder", ["root", "work"])
def test_existing_role_owner_wins(tmp_path, holder):
    root = install(tmp_path, "hermes-setup", "work")
    path = meta(root, "hermes-setup", "description: x\n")
    if holder == "root":
        (root / "profile.yaml").write_text("role: setup\n")
    else:
        meta(root, "work", "role: setup\n")
    assert apply(root, "0.21.5", "setup-adopt", machine(env=GUIDED))[0] == [True]
    assert path.read_text() == "description: x\n"


@pytest.mark.parametrize("text", [None, "- not\n- a mapping\n", "a: [unclosed\n"])
def test_missing_or_damaged_metadata_gets_the_role(tmp_path, text):
    # H14: the loader returns None and the writer starts from an empty mapping.
    root = install(tmp_path, "hermes-setup")
    path = root / "profiles/hermes-setup/profile.yaml"
    if text is not None:
        path.write_text(text)
    apply(root, "0.21.5", "setup-adopt", machine(env=GUIDED, umask=0o022))
    assert path.read_text() == "role: setup\n"
    if text is None:
        assert mode(path) == 0o644


def test_creation_of_the_setup_profile_is_owed(tmp_path):
    root = install(tmp_path, "work")
    _, owed = apply(root, "0.21.5", "setup-adopt", machine(env=GUIDED), owed_ok=True)
    assert [o.kind for o in owed] == ["damaged"] and "creates the setup profile" in owed[0].message
    assert not (root / "profiles/hermes-setup").exists()


def sessions(home: Path, rows: int) -> None:
    with closing(sqlite3.connect(home / "state.db")) as db:
        db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, model TEXT)")
        db.executemany("INSERT INTO sessions VALUES (?, 'x')", [(str(i),) for i in range(rows)])
        db.commit()


INTRO = "The earlier setup introduction could not be assigned to a profile."


@pytest.mark.parametrize("target", ["0.21.6", "0.21.7"])
@pytest.mark.parametrize("section", ["", "onboarding: old\n", "onboarding:\n  seen: []\n",
                                     "onboarding:\n  seen:\n    other: true\n    setup_intro: false\n"])
def test_guided_root_latches_once(tmp_path, target, section):
    root = install(tmp_path)
    sessions(root, 1)
    path = root / "config.yaml"
    before = "model: x  # keep me\n" + section
    path.write_text(before)
    assert apply(root, target, "returning-user") == ([True], [])
    assert path.read_text() == before
    assert apply(root, target, "returning-user", machine(GUIDED)) == ([False], [])
    saved = path.read_text()
    assert "# keep me" in saved
    expected = {"setup_intro": True}
    if "other" in section:
        expected["other"] = True
    assert yaml.safe_load(saved) == {"model": "x", "onboarding": {"seen": expected}}
    assert apply(root, target, "returning-user", machine(GUIDED)) == ([True], [])
    assert path.read_text() == saved


@pytest.mark.parametrize("target", ["0.21.6", "0.21.7"])
def test_missing_config_with_history(tmp_path, target):
    root = install(tmp_path)
    sessions(root, 1)
    path = root / "config.yaml"
    path.unlink()
    apply(root, target, "returning-user", machine(GUIDED))
    assert yaml.safe_load(path.read_text()) == {"onboarding": {"seen": {"setup_intro": True}}}


@pytest.mark.parametrize("target", ["0.21.6", "0.21.7"])
@pytest.mark.parametrize("flag", ["true", "'already'", None])
def test_no_history_or_already_seen(tmp_path, target, flag):
    root = install(tmp_path)
    sessions(root, int(flag is not None))
    path = root / "config.yaml"
    if flag:
        path.write_text(f"onboarding:\n  seen:\n    setup_intro: {flag}\n")
    before = path.read_bytes()
    assert apply(root, target, "returning-user", machine(GUIDED)) == ([True], [])
    assert path.read_bytes() == before


@pytest.mark.parametrize("target", ["0.21.6", "0.21.7"])
def test_ambiguous_owner_only_notices(tmp_path, target):
    root = install(tmp_path, "work")
    _, owed = apply(root, target, "returning-user", machine(GUIDED), owed_ok=True)
    assert sorted((o.home, o.message) for o in owed) == [("profile:work", INTRO), ("root", INTRO)]
    for home in (root, root / "profiles/work"):
        assert (home / "config.yaml").read_text() == "model: x\n"


@pytest.mark.parametrize("copy_denied", [False, True])
def test_h14_read_denial_still_attempts_atomic_save(tmp_path, monkeypatch, copy_denied):
    root = install(tmp_path, "hermes-setup")
    before = "description: previous\n"
    path = meta(root, "hermes-setup", before)
    read, copy = View.read_bytes, staging.copy_file
    attempts = []

    def denied(self, rel):
        if self.home.path == path.parent and rel == path.name:
            raise PermissionError("metadata read denied")
        return read(self, rel)

    def stage(src, dst, **kwargs):
        if src == path:
            attempts.append(src)
            if copy_denied:
                raise PermissionError("rollback copy denied")
        return copy(src, dst, **kwargs)

    monkeypatch.setattr(View, "read_bytes", denied)
    monkeypatch.setattr(staging, "copy_file", stage)
    flags, owed = apply(root, "0.21.5", "setup-adopt", machine(GUIDED), owed_ok=True)
    assert flags == [False] and attempts == [path]
    if copy_denied:
        assert [o.kind for o in owed] == ["damaged"]
        assert "H14" in owed[0].message and "rollback" in owed[0].message
        assert path.read_text() == before
    else:
        assert not owed and path.read_text() == "role: setup\n"
        assert mode(path) == 0o640


def test_returning_user_conditions(tmp_path):
    root = install(tmp_path)
    sessions(root, 0)
    assert apply(root, "0.21.6", "returning-user", machine(env=GUIDED))[1] == []  # empty DB: no history
    (tmp_path / "b").mkdir()
    work = install(tmp_path / "b", "work")
    _, owed = apply(work, "0.21.6", "returning-user", machine(env=GUIDED), owed_ok=True)
    assert sorted(o.home for o in owed) == ["profile:work", "root"]  # a profile the user made
    (work / "config.yaml").write_text("onboarding:\n  seen:\n    setup_intro: yes\n")
    _, owed = apply(work, "0.21.6", "returning-user", machine(env=GUIDED), owed_ok=True)
    assert [o.home for o in owed] == ["profile:work"]  # the root is latched already
    (work / "profiles/work/.setup-profile.json").write_text("{}")
    assert apply(work, "0.21.6", "returning-user", machine(env=GUIDED))[1] == []  # a guide exists


@pytest.mark.parametrize("target", ["0.21.6", "0.21.7"])
def test_guided_root_does_not_replace_unreadable_config(tmp_path, target, monkeypatch):
    root = install(tmp_path)
    sessions(root, 1)
    read = View.read_bytes

    def denied(self, rel):
        if self.home.path == root and rel == "config.yaml":
            raise PermissionError("config read denied")
        return read(self, rel)

    monkeypatch.setattr(View, "read_bytes", denied)
    _, owed = apply(root, target, "returning-user", machine(GUIDED), owed_ok=True)
    assert [o.kind for o in owed] == ["damaged"] and "H15" in owed[0].message
    assert (root / "config.yaml").read_text() == "model: x\n"


@pytest.mark.parametrize("target", ["0.21.6", "0.21.7"])
def test_skeletal_profile_is_not_a_launch_candidate(tmp_path, target):
    root = install(tmp_path)
    skeleton = root / "profiles/empty"
    skeleton.mkdir(parents=True)
    sessions(root, 1)
    apply(root, target, "returning-user", machine(GUIDED))
    assert "setup_intro: true" in (root / "config.yaml").read_text()
    assert not (skeleton / "config.yaml").exists()


def earlier_edit(text: bytes):
    """An earlier pass's staged config.yaml edit in the same transaction (root scope)."""
    from hermes_upgrade.engine.api import Step

    def stage(ctx):
        ctx.home.write_bytes("config.yaml", text)

    return Step("fixture-earlier", "fixture earlier edit", "root", lambda ctx: True, stage)


@pytest.mark.parametrize("target", ["0.21.6", "0.21.7"])
@pytest.mark.parametrize("earlier", [False, True])
def test_failed_publication_is_mark_seen_false_and_keeps_other_work(tmp_path, target, earlier,
                                                                      monkeypatch):
    # HI-07: the tagged mark_seen catches a failed write and returns False (v0.21.6
    # agent/onboarding.py:232-252); the next start retries. A scoped report, no rollback, and an
    # earlier pass's staged edit of the same file is kept (only this call's change is undone).
    root = install(tmp_path)
    sessions(root, 1)
    write = View.write_bytes

    def torn(self, rel, data):
        if rel == "config.yaml" and b"setup_intro" in data:
            write(self, rel, data[:7])  # a partly staged image, then the failure
            raise PermissionError("synthetic config stage denial")
        return write(self, rel, data)

    monkeypatch.setattr(View, "write_bytes", torn)
    steps = (earlier_edit(b"model: y  # earlier pass\n"),) if earlier else ()
    skipped, owed = apply(root, target, "returning-user", machine(GUIDED), owed_ok=True, before=steps)
    assert skipped[-1] is False
    assert [o.kind for o in owed] == ["damaged"] and "H15" in owed[0].message
    assert "not latched" in owed[0].message
    expected = "model: y  # earlier pass\n" if earlier else "model: x\n"
    assert (root / "config.yaml").read_text() == expected
    assert not (root / ".upgrade").exists() or not any((root / ".upgrade").glob("txn-*/stage/*"))


@pytest.mark.parametrize("target", ["0.21.6", "0.21.7"])
@pytest.mark.parametrize("selection", ["default", "work"])
def test_declared_desktop_launch_profile_settles_that_home(tmp_path, target, selection):
    # Coordinator ruling (HI-07): a declared Desktop launch profile naming one live home proves the
    # launch home; it alone is latched, no H15.
    root = install(tmp_path, "work")
    sessions(root, 1)
    launch = root if selection == "default" else root / "profiles/work"
    other = root / "profiles/work" if selection == "default" else root
    facts = machine(GUIDED, desktop_launch_profile=selection)
    _, owed = apply(root, target, "returning-user", facts)
    assert owed == []
    assert yaml.safe_load((launch / "config.yaml").read_text()) == {
        "model": "x", "onboarding": {"seen": {"setup_intro": True}}}
    assert (other / "config.yaml").read_text() == "model: x\n"
    assert apply(root, target, "returning-user", facts) == ([True, True], [])


@pytest.mark.parametrize("target", ["0.21.6", "0.21.7"])
@pytest.mark.parametrize("selection", [None, "ghost", "empty"])
def test_unproved_desktop_launch_profile_keeps_h15(tmp_path, target, selection):
    # Absent, a name with no live home, or a skeletal profile (not in the release roster): never a
    # guess. H15 for every home whose latch depends on the launch choice, nothing written.
    root = install(tmp_path, "work")
    (root / "profiles/empty").mkdir()
    _, owed = apply(root, target, "returning-user", machine(GUIDED, desktop_launch_profile=selection),
                    owed_ok=True)
    assert sorted((o.home, o.message) for o in owed) == [("profile:work", INTRO), ("root", INTRO)]
    for home in (root, root / "profiles/work"):
        assert (home / "config.yaml").read_text() == "model: x\n"


def test_setup_adopt_crash_after_commit_intent(tmp_path):
    # docs/ROUTINES.md, Crash: once per pass (no published pair exercises this pass).
    root = install(tmp_path, "hermes-setup")
    path = meta(root, "hermes-setup", "description: x\n")
    crash_after_intent(root, "0.21.5", "setup-adopt", GUIDED)
    assert path.read_text() == "description: x\nrole: setup\n"
    assert apply(root, "0.21.5", "setup-adopt", machine(GUIDED))[0] == [True]


def test_returning_user_crash_after_commit_intent(tmp_path):
    root = install(tmp_path)
    sessions(root, 1)
    crash_after_intent(root, "0.21.6", "returning-user", GUIDED)
    assert yaml.safe_load((root / "config.yaml").read_text()) == {
        "model": "x", "onboarding": {"seen": {"setup_intro": True}}}
    assert apply(root, "0.21.6", "returning-user", machine(GUIDED)) == ([True], [])
