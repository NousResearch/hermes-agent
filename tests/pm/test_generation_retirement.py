"""A process learns when it pins a dependency generation the install no longer selects (#137116).

Every Hermes process leases the generation it boots on. A later rebuild selects another one, and the
old one cannot be reclaimed while that lease lives. ``superseded_generations`` is how a long-lived
service finds out it is the holder, so it can restart onto the selection.
"""

from hermes_cli.runtime_state import collect_generations
from pm.environments import install_state_dir
from tests._fixtures.dependency_generations import make_generations, read_line, select, spawn_reader, stop_reader

PROBE = '''
from pm.generation_retirement import superseded_generations
for _command in sys.stdin:
    say(",".join(g.name for g in superseded_generations(Path(sys.argv[1]))) or "-")
'''


def _probe(child) -> str:
    child.stdin.write("probe\n")
    child.stdin.flush()
    return read_line(child)


def test_a_reader_reports_the_generation_a_rebuild_superseded(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    environments = make_generations(repo, "first", "second")
    select(repo, "first")
    booted_before = spawn_reader(repo, PROBE, home=tmp_path)
    booted_after = None
    try:
        assert _probe(booted_before) == "-", "a reader on the selection pins nothing superseded"
        select(repo, "second")
        assert _probe(booted_before) == "first"
        booted_after = spawn_reader(repo, PROBE, home=tmp_path)
        assert _probe(booted_after) == "-", "a reader booted after the rebuild pins only the selection"
        # While a publication is mid-commit its selection may still roll back: no verdict.
        journal = install_state_dir(repo) / "publication.json"
        journal.write_text("{}", encoding="utf-8")
        assert _probe(booted_before) == "-"
        journal.unlink()
        leased: list = []
        assert collect_generations(repo, min_age_seconds=0, leased_generations=leased) == []
        assert [g.name for g in leased] == ["first"]
    finally:
        for child in (booted_before, booted_after):
            if child is not None:
                stop_reader(child)
    assert [g.name for g in collect_generations(repo, min_age_seconds=0)] == ["first"]
    assert (environments / "second").is_dir()


def _make_aged_install(tmp_path, monkeypatch):
    import os
    import time

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    environments = make_generations(repo, "old", "new")
    marker = environments / "old" / ".lease-managed"
    aged = time.time() - 172800
    os.utime(marker, (aged, aged))
    select(repo, "new")
    return repo, environments


def _corrupt_runtime_selection(repo, record: str):
    runtime = install_state_dir(repo) / "pm-runtime"
    generation = runtime / "generations" / "superseded"
    generation.mkdir(parents=True)
    (generation / "pm-runtime.json").write_text("{}", encoding="utf-8")
    (generation / ".lease-managed").touch()
    (runtime / "selected.json").write_text(record, encoding="utf-8")
    return generation


def test_collect_unused_skips_when_runtime_lock_is_held(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from hermes_cli.runtime_state import runtime_lock
    from pm.generation_retirement import collect_unused

    repo, environments = _make_aged_install(tmp_path, monkeypatch)
    with runtime_lock(repo) as held:
        assert held
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(collect_unused, repo).result(timeout=5)
    assert (environments / "old").is_dir()


def test_container_refresh_collects_before_its_current_or_rebuild_decision(tmp_path, monkeypatch):
    from pm import recovery

    repo, environments = _make_aged_install(tmp_path, monkeypatch)
    monkeypatch.setattr("pm.paths.repo_root", lambda: repo)
    monkeypatch.setattr(recovery, "_baseline_gaps", lambda root: [])

    def current(**kwargs):
        assert not (environments / "old").exists()
        assert (environments / "new").is_dir()
        return True

    monkeypatch.setattr("pm.install.venv_is_current", current)
    assert recovery.refresh_dependencies(repo) == "current"


def test_sync_venv_collects_unleased_old_generations_before_build_lock(tmp_path, monkeypatch):
    import pytest

    from pm import install as engine
    from pm.plugin_inputs import Members

    for operation in ("lazy", "plugin", "repair", "update"):
        sub = tmp_path / operation
        sub.mkdir()
        repo, environments = _make_aged_install(sub, monkeypatch)
        monkeypatch.setattr(engine.paths, "repo_root", lambda r=repo: r)
        monkeypatch.setattr(engine, "_feature_policy", lambda *a, **kw: ([], False))
        monkeypatch.setattr(engine, "get_package", lambda name: None)

        class ReachedBuild(Exception):
            pass

        def build_lock(**kwargs):
            assert not (environments / "old").exists()
            assert (environments / "new").is_dir()
            raise ReachedBuild

        monkeypatch.setattr(engine, "_venv_install_lock", build_lock)
        with pytest.raises(ReachedBuild):
            engine.sync_venv(
                extras=["fal"] if operation == "lazy" else None,
                plugins=Members([]) if operation == "plugin" else None,
                repair=operation == "repair",
                explicit=operation == "update",
            )


def test_malformed_runtime_selection_refuses_deletion_and_does_not_block_sync(tmp_path, monkeypatch):
    import pytest

    from pm import install as engine
    from pm.generation_retirement import collect_unused
    from pm.runtime import collect_runtime_generations

    for idx, record in enumerate(("[]", '{"generation": 5}')):
        sub = tmp_path / f"case-{idx}"
        sub.mkdir()
        repo, environments = _make_aged_install(sub, monkeypatch)
        runtime_gen = _corrupt_runtime_selection(repo, record)

        with pytest.raises(ValueError, match="unreadable PM runtime selection"):
            collect_runtime_generations(install_state_dir(repo) / "pm-runtime")
        assert runtime_gen.is_dir()

        removed = collect_unused(repo)
        assert runtime_gen.is_dir()
        assert [g.name for g in removed] == ["old"]
        assert (environments / "new").is_dir()

        monkeypatch.setattr(engine.paths, "repo_root", lambda r=repo: r)
        monkeypatch.setattr(engine, "_feature_policy", lambda *a, **kw: ([], False))
        monkeypatch.setattr(engine, "get_package", lambda name: None)

        class ReachedBuild(Exception):
            pass

        monkeypatch.setattr(engine, "_venv_install_lock", lambda **kwargs: (_ for _ in ()).throw(ReachedBuild()))
        with pytest.raises(ReachedBuild):
            engine.sync_venv(explicit=True)
        assert runtime_gen.is_dir()
