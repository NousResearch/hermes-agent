"""The idle skill watcher must not treat a backend cwd as a host path."""


def test_removed_published_project_does_not_probe_remote_cwd(monkeypatch, tmp_path, caplog):
    from agent import skill_commands
    from tui_gateway.change_watcher import _skills_sig

    monkeypatch.setenv('TERMINAL_ENV', 'docker')
    monkeypatch.setenv('TERMINAL_CWD', '/container-only-watcher-workspace')
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    missing_project = str(tmp_path / 'removed-project')
    monkeypatch.setattr(skill_commands, '_skill_commands_by_key', {('cli', str(home), missing_project): {}})
    _skills_sig()
    assert 'TERMINAL_CWD does not exist' not in caplog.text


def test_local_watcher_continues_to_track_trusted_project_skills(monkeypatch, tmp_path):
    from agent import skill_commands, skill_utils
    from tui_gateway.change_watcher import _skills_sig

    project = tmp_path / 'project'
    project.mkdir()
    (project / '.git').mkdir()
    project_skills = project / '.hermes' / 'skills'
    project_skills.mkdir(parents=True)
    monkeypatch.setenv('TERMINAL_ENV', 'local')
    monkeypatch.setenv('TERMINAL_CWD', str(project))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(skill_commands, '_skill_commands_by_key', {})
    monkeypatch.setattr(skill_utils, '_project_trusted_dirs_from_config', lambda: {project.resolve()})
    before = _skills_sig()
    (project_skills / 'new-skill').mkdir()
    assert _skills_sig() != before


def test_remote_ambient_watcher_tracks_profile_skills_without_host_cwd_probe(monkeypatch, tmp_path, caplog):
    from agent import skill_commands
    from tui_gateway.change_watcher import _skills_sig

    monkeypatch.setenv('TERMINAL_ENV', 'docker')
    monkeypatch.setenv('TERMINAL_CWD', '/container-only-watcher-workspace')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(skill_commands, '_skill_commands_by_key', {})
    skills = tmp_path / 'skills'
    skills.mkdir()
    before = _skills_sig()
    assert 'TERMINAL_CWD does not exist' not in caplog.text
    (skills / 'new-skill').mkdir()
    assert _skills_sig() != before
