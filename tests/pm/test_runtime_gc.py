"""Superseded and aborted PM runtime generations are collected; running workers are not."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from pm.package import InstallError
from pm.runtime import collect_runtime_generations


def _generation(root: Path, name: str, *, published: bool = True, leased: bool = True) -> Path:
    generation = root / "generations" / name
    generation.mkdir(parents=True)
    if leased:
        (generation / ".lease-managed").touch()
    if published:
        (generation / "pm-runtime.json").write_text(json.dumps({"inputs": name}), encoding="utf-8")
    return generation


def test_collector_keeps_selected_leased_and_pre_lease_generations(tmp_path):
    from hermes_cli.runtime_state import lease_directory

    root = tmp_path / "pm-runtime"
    selected = _generation(root, "selected")
    busy = _generation(root, "busy")
    idle = _generation(root, "idle")
    legacy = _generation(root, "legacy", leased=False)
    aborted = _generation(root, "aborted", published=False)
    (root / "selected.json").write_text(json.dumps({"generation": "generations/selected"}), encoding="utf-8")
    release = lease_directory(busy)
    lease_directory(idle)()

    removed = collect_runtime_generations(root)

    assert set(removed) == {idle, aborted}
    assert selected.is_dir() and busy.is_dir() and legacy.is_dir()
    release()
    assert collect_runtime_generations(root) == [busy]


def test_collector_yields_to_an_in_flight_stage(tmp_path):
    from pm.filesystem import lock_fd

    root = tmp_path / "pm-runtime"
    aborted = _generation(root, "aborted", published=False)
    root.mkdir(exist_ok=True)
    with (root / ".prepare.lock").open("a+b") as lock:
        assert lock_fd(lock.fileno(), wait=False)
        assert collect_runtime_generations(root) == []
    assert aborted.is_dir()
    assert collect_runtime_generations(root) == [aborted]


@pytest.mark.platforms("any")
def test_next_reader_removes_lease_left_by_hard_exit(tmp_path):
    from hermes_cli.runtime_state import lease_directory, lease_dirs

    generation = _generation(tmp_path / "pm-runtime", "selected")
    code = """
import os
import sys
from pathlib import Path
from hermes_cli.runtime_state import lease_directory

lease_directory(Path(sys.argv[1]))
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", code, str(generation)], check=True, env=dict(os.environ))
    leases = lease_dirs(generation)[0]
    stale = list(leases.iterdir())
    assert len(stale) == 1

    release = lease_directory(generation)
    try:
        active = list(leases.iterdir())
        assert len(active) == 1
        assert active[0] not in stale
    finally:
        release()

    assert list(leases.iterdir()) == []


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root opens mode-0 files")
def test_prune_keeps_unopenable_sibling_lease(tmp_path):
    """A lease this user cannot open (root-owned, `sudo hermes` on the same checkout) is HELD:
    boot never raises and GC never collects."""
    from hermes_cli.runtime_state import lease_directory, lease_dirs, leases_held

    generation = _generation(tmp_path / "pm-runtime", "selected")
    leases = lease_dirs(generation)[0]
    leases.mkdir(parents=True)
    foreign = leases / "foreign"
    foreign.touch()
    foreign.chmod(0)
    try:
        lease_directory(generation)()
        assert foreign.exists()
        assert leases_held(generation)
    finally:
        foreign.chmod(0o600)


@pytest.mark.platforms("posix")
def test_lease_taken_while_a_peer_pruned_it_is_retaken(tmp_path, monkeypatch):
    """A peer's prune can lock-and-unlink our lease between create and flock; the writer must
    end up holding a lease the collectors can see, never an unlinked inode."""
    from hermes_cli import runtime_state
    from hermes_cli.runtime_state import lease_directory, lease_dirs, leases_held

    generation = _generation(tmp_path / "pm-runtime", "selected")
    leases = lease_dirs(generation)[0]
    real_lock = runtime_state._lock
    raced = []

    def racing_lock(fd, *, wait, **kw):
        if wait and not raced:  # the writer's first take: a peer pruned the file first
            for stray in leases.iterdir():
                stray.unlink()
            raced.append(fd)
        return real_lock(fd, wait=wait, **kw)

    monkeypatch.setattr(runtime_state, "_lock", racing_lock)
    release = lease_directory(generation)
    try:
        assert raced
        assert len(list(leases.iterdir())) == 1
        assert leases_held(generation)
    finally:
        release()
    assert list(leases.iterdir()) == []


# A pm-runtime's selection record is machine-owned. A truncated or edited one used to
# reach the reader as a JSONDecodeError, and a record naming a missing/odd generation as
# a KeyError or as a prune of the generation actually in use (#180663).
CORRUPT_SELECTIONS = [
    pytest.param(b'{"generation": "generati', id="truncated-json"),
    pytest.param(b"", id="empty-file"),
    pytest.param(b"\xff\xfe", id="not-utf8"),
    pytest.param(b"[]", id="list"),
    pytest.param(b"null", id="null"),
    pytest.param(b'"x"', id="string"),
]

UNSAFE_GENERATIONS = [
    pytest.param(123, id="number"),
    pytest.param(None, id="null"),
    pytest.param("", id="empty"),
    pytest.param("generations", id="no-name"),
    pytest.param("live", id="not-under-generations"),
    pytest.param("generations/..", id="dotdot"),
    pytest.param("generations/.", id="dot"),
    pytest.param("generations/./..", id="dot-dotdot"),
    pytest.param("./generations/..", id="leading-dot"),
    pytest.param("generations\\..", id="backslash"),
    pytest.param("../generations/live", id="traversal"),
    pytest.param("/generations/live", id="absolute"),
]


def _staging(monkeypatch, tmp_path):
    """``prepare_runtime`` with staging stubbed out, so its selection record decides."""
    from pm import runtime

    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname = 'fixture'\n", encoding="utf-8")
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    staged = []

    def stage(uv, python, environment, **_):
        staged.append(python)
        environment.mkdir(parents=True)
        return runtime._python(environment)

    monkeypatch.setattr("pm.runtime_stage.stage_runtime", stage)
    monkeypatch.setattr("pm.runtime._validate", lambda python, env: "")
    monkeypatch.setattr("pm.runtime._hold_for_children", lambda environment: None)
    return runtime, project, staged


@pytest.mark.parametrize("corrupt", CORRUPT_SELECTIONS)
def test_prepare_reports_an_unreadable_selection_instead_of_crashing(tmp_path, monkeypatch, corrupt):
    runtime, project, staged = _staging(monkeypatch, tmp_path)
    root = tmp_path / "pm-runtime"
    root.mkdir()
    selected = root / "selected.json"
    selected.write_bytes(corrupt)

    with pytest.raises(InstallError) as raised:
        runtime.prepare_runtime(tmp_path / "uv", Path(sys.executable), root, project=project)

    assert raised.value.package == "pm-runtime"
    assert str(selected) in str(raised.value)
    assert staged == []  # nothing was published over the record it could not read


@pytest.mark.parametrize("corrupt", CORRUPT_SELECTIONS)
def test_collector_prunes_nothing_when_the_selection_is_unreadable(tmp_path, corrupt):
    root = tmp_path / "pm-runtime"
    live = _generation(root, "live")
    superseded = _generation(root, "superseded")
    (root / "selected.json").write_bytes(corrupt)

    assert collect_runtime_generations(root) == []
    assert live.is_dir() and superseded.is_dir()


@pytest.mark.parametrize("generation", UNSAFE_GENERATIONS)
def test_a_selection_naming_no_real_generation_is_rejected(tmp_path, monkeypatch, generation):
    runtime, project, staged = _staging(monkeypatch, tmp_path)
    root = tmp_path / "pm-runtime"
    live = _generation(root, "live")
    superseded = _generation(root, "superseded")
    (root / "selected.json").write_text(json.dumps({
        "inputs": runtime._inputs(project, Path(sys.executable)), "generation": generation,
    }), encoding="utf-8")

    with pytest.raises(InstallError, match="invalid runtime selection"):
        runtime.prepare_runtime(tmp_path / "uv", Path(sys.executable), root, project=project)

    assert staged == []
    assert collect_runtime_generations(root) == []
    assert live.is_dir() and superseded.is_dir()


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root opens mode-0 files")
def test_an_unreadable_selection_stays_a_permission_error(tmp_path, monkeypatch):
    """The launchers answer a bare PermissionError with their `chmod` guidance; an
    InstallError here would bury that under "reinstall this application"."""
    runtime, project, staged = _staging(monkeypatch, tmp_path)
    root = tmp_path / "pm-runtime"
    root.mkdir()
    selected = root / "selected.json"
    selected.write_text("{}", encoding="utf-8")
    superseded = _generation(root, "superseded")
    selected.chmod(0)
    try:
        with pytest.raises(PermissionError):
            runtime.prepare_runtime(tmp_path / "uv", Path(sys.executable), root, project=project)
        assert staged == []
        assert collect_runtime_generations(root) == []
        assert superseded.is_dir()
    finally:
        selected.chmod(0o600)


def test_no_selection_at_all_still_collects_superseded_generations(tmp_path):
    """Skipping a corrupt record must not become skipping maintenance entirely."""
    root = tmp_path / "pm-runtime"
    superseded = _generation(root, "superseded")
    assert collect_runtime_generations(root) == [superseded]
    (root / "selected.json").write_text("{}", encoding="utf-8")
    stale = _generation(root, "stale")
    assert collect_runtime_generations(root) == [stale]
