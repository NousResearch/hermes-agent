"""Recovery does not overwrite a config edited after interrupted publication."""
import pytest


def test_recovery_refuses_to_replace_newer_config(tmp_path, monkeypatch):
    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.publication import PluginSelection
    from pm import paths
    from pm.environments import install_state_dir

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    config = tmp_path / "config.yaml"
    config.write_bytes(b"plugins:\n  enabled: [old]\n")
    with runtime_lock(repo):
        PluginSelection({"home": str(config.parent), "enabled": ["new"], "disabled": []}).publish(repo)
        config.write_bytes(config.read_bytes() + b"model: user-choice\n")
        changed = config.read_bytes()
        with pytest.raises(RuntimeError, match="config changed"):
            recover_publication(repo)
    assert config.read_bytes() == changed
    assert (install_state_dir(repo) / "publication.json").is_file()


@pytest.mark.require_symlinks
@pytest.mark.parametrize("copied", ["before", "published"])
def test_recovery_restores_the_file_publication_wrote_not_where_the_link_leads_now(tmp_path, monkeypatch, copied):
    """A config.yaml linked into the user's dotfiles is redirected to a copy after an interrupted publication.
    The copy's bytes read as already restored, or as still to restore: only the journaled path tells."""
    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.publication import PluginSelection
    from pm import paths
    from pm.environments import install_state_dir

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    before = b"plugins:\n  enabled: [old]\n"
    written, other = tmp_path / "dotfiles.yaml", tmp_path / "other.yaml"
    written.write_bytes(before)
    config = home / "config.yaml"
    config.symlink_to(written)
    journal = install_state_dir(repo) / "publication.json"
    with runtime_lock(repo):
        PluginSelection({"home": str(home), "enabled": ["new"], "disabled": []}).publish(repo)
        published = written.read_bytes()
        assert published != before
        copy = {"before": before, "published": published}[copied]
        other.write_bytes(copy)
        config.unlink()
        config.symlink_to(other)
        with pytest.raises(RuntimeError, match="point it back"):
            recover_publication(repo)
        assert (written.read_bytes(), other.read_bytes()) == (published, copy)
        assert journal.is_file()

        config.unlink()
        config.symlink_to(written)
        recover_publication(repo)
    assert config.is_symlink()
    assert (written.read_bytes(), other.read_bytes()) == (before, copy)
    assert not journal.exists()
