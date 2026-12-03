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
