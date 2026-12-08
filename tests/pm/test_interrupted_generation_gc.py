from hermes_cli.runtime_state import collect_generations, lease_directory


def test_collects_interrupted_build_without_retiring_recent_generations(tmp_path, monkeypatch):
    from pm import environments
    from hermes_cli import runtime_state

    state = tmp_path / "install"
    generations = state / "environments"
    candidates = {}
    for name in ("selected", "recent", "interrupted", "busy"):
        generation = generations / name
        generation.mkdir(parents=True)
        (generation / ".lease-managed").touch()
        candidates[name] = generation

    for name in ("interrupted", "busy"):
        (candidates[name] / ".build-incomplete").touch()

    monkeypatch.setattr(runtime_state, "install_state_dir", lambda _: state)
    monkeypatch.setattr(environments, "selected_venv", lambda _: candidates["selected"] / "venv")
    release = lease_directory(candidates["busy"])
    try:
        assert collect_generations(tmp_path) == [candidates["interrupted"]]
        assert not candidates["interrupted"].exists()
        assert all(candidates[name].is_dir() for name in ("selected", "recent", "busy"))
    finally:
        release()
