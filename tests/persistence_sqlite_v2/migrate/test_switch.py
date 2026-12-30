"""P7, the switch. Runs the command in a subprocess through ``kill_wrapper``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from persistence.sqlite_v2.migrate._layout import Layout
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    return kw.build_template(tmp_path_factory.mktemp("switch") / "template" / "home")


@pytest.fixture
def home(template, tmp_path) -> Path:
    return kw.copy_home(template, tmp_path / "case" / "home")


def _inspect(home: Path) -> dict:
    done = kw.run(home, {"kind": "inspect"})
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_switch_refuses_on_failed_checks(home):
    """The negative control of P6: one corrupted staged row fails the checks; P7 refuses; config stays sqlite and
    the home is untouched."""
    before = kw.canonical(home / "state.db")
    done = kw.run(home, {"kind": "corrupt", "target": "P4:done", "home": str(home)})
    assert done.returncode == 1, done.stdout + done.stderr
    assert "(checks_failed)" in done.stdout
    layout = Layout(home)
    checks = json.loads(layout.checks_json.read_text())
    assert checks["all_pass"] is False and [c["name"] for c in checks["checks"] if not c["pass"]]
    assert not layout.switch_json.exists() and not layout.legacy.exists()
    assert kw.provider(home) == "sqlite" and kw.store_kind(home / "state.db") == "legacy"
    assert kw.canonical(home / "state.db") == before and kw.invariant(home) == []
    assert not (home / "payloads.db").exists() and not (home / "projections.db").exists()


def test_switch_refuses_files_changed_after_the_checks_and_a_rerun_rebuilds(home):
    """A staged file touched after CHECKS.json was written makes P7 refuse with nothing switched; the rerun finds the
    staged files changed, rebuilds them from the backup and switches."""
    done = kw.run(home, {"kind": "touch", "target": "P6:done", "home": str(home)})
    assert done.returncode == 1, done.stdout + done.stderr
    assert "(changed)" in done.stdout
    assert kw.provider(home) == "sqlite" and kw.store_kind(home / "state.db") == "legacy"
    assert not Layout(home).switch_json.exists()
    again = kw.run(home, {})
    assert again.returncode == 0, again.stdout + again.stderr
    assert kw.provider(home) == "sqlite-v2" and kw.store_kind(home / "state.db") == "v2"
    assert len(list(Layout(home).work.glob("work.stale-*"))) == 1


@pytest.mark.parametrize("point,kind", [("P7:planned", "legacy"), ("P7:sidecars", "legacy"), ("P7:linked", "legacy"),
                                        ("P7:siblings", "legacy"), ("P7:replaced", "v2"),
                                        ("P7:configured", "v2")])
def test_switch_keeps_a_store_at_state_db_at_every_step(home, point, kind):
    """Stopped at each switch step, ``state.db`` exists and opens under the configured provider, or (sqlite-v2 file,
    config sqlite) the legacy open refuses the sqlite-v2 store without writing; it is never missing."""
    done = kw.run(home, {"kind": "point", "target": point, "marker": str(home.parent / "m.json")})
    assert done.returncode == -9, done.stdout + done.stderr
    assert kw.store_kind(home / "state.db") == kind
    assert kw.invariant(home) == []
    seen = _inspect(home)
    if kind == "legacy":
        assert seen["opened"] is True and kw.provider(home) == "sqlite"
    elif kw.provider(home) == "sqlite":
        assert seen["opened"] is False and seen["v2_objects_unchanged"] is True, seen
    else:
        assert seen["opened"] is True, seen
    again = kw.run(home, {})
    assert again.returncode == 0, again.stdout + again.stderr
    assert kw.provider(home) == "sqlite-v2" and kw.store_kind(home / "state.db") == "v2"


def test_switch_refuses_when_a_sibling_name_is_taken(home):
    (home / "payloads.db").write_bytes(b"someone else's file")
    done = kw.run(home, {})
    assert done.returncode == 1, done.stdout + done.stderr
    assert "(changed)" in done.stdout and "payloads.db" in done.stdout
    assert kw.provider(home) == "sqlite" and kw.store_kind(home / "state.db") == "legacy"
    assert (home / "payloads.db").read_bytes() == b"someone else's file"


def test_leftovers_of_an_earlier_sqlite_v2_store_do_not_block_a_migration(home, tmp_path):
    """An import of an older backup puts the legacy store back and leaves the sqlite-v2 siblings beside it."""
    legacy = (home / "state.db").read_bytes()
    assert kw.run(home, {}).returncode == 0
    old = (home / "payloads.db").read_bytes()
    (home / "state.db").write_bytes(legacy)
    kw.write_config(home, "sqlite")
    import shutil
    shutil.rmtree(Layout(home).work)
    done = kw.run(home, {})
    assert done.returncode == 0, done.stdout + done.stderr
    assert kw.provider(home) == "sqlite-v2" and kw.store_kind(home / "state.db") == "v2"
    assert old in [p.read_bytes() for p in home.glob("state.db.v2-retired-*/payloads.db")]
