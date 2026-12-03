"""Migration persists one complete document and rolls back a failing step."""

from ruamel.yaml import YAML

yaml = YAML(typ="safe")

from hermes_cli import config, config_migrations


OLD_CONFIG = """\
# Keep this user's comment
_config_version: 34
display:
  background_process_notifications: all
delegation:
  max_iterations: 50
  max_concurrent_children: 3
custom_setting: preserved
"""


def _prepare(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text(OLD_CONFIG, encoding="utf-8")
    writes = []
    replace = config.atomic_config_replace

    def record_write(*args, **kwargs):
        writes.append(1)
        return replace(*args, **kwargs)

    monkeypatch.setattr(config, "atomic_config_replace", record_write)
    return path, writes


def test_multiple_steps_and_stamp_are_written_once(tmp_path, monkeypatch):
    path, writes = _prepare(tmp_path, monkeypatch)
    config.migrate_config(interactive=False, quiet=True)
    text = path.read_text(encoding="utf-8")
    raw = yaml.load(text)

    assert raw["_config_version"] == config.DEFAULT_CONFIG["_config_version"]
    assert raw["display"]["background_process_notifications"] == "concise"
    # Default-valued results may be stripped from disk, but must load correctly.
    loaded = config.load_config()
    assert loaded["delegation"]["max_iterations"] == 250
    assert loaded["delegation"]["max_concurrent_children"] == 10
    assert raw["custom_setting"] == "preserved"
    assert "# Keep this user's comment" in text
    assert len(writes) == 1


def test_failing_step_rolls_back_its_changes_and_stops_later_steps(tmp_path, monkeypatch):
    path, writes = _prepare(tmp_path, monkeypatch)
    steps = list(config_migrations.MIGRATIONS)
    original = dict(steps)[36]

    def fail_after_mutation(doc, results, quiet):
        original(doc, results, quiet)
        raise RuntimeError("injected migration failure")

    monkeypatch.setattr(config_migrations, "MIGRATIONS", tuple(
        (version, fail_after_mutation if version == 36 else step)
        for version, step in steps
    ))
    result = config.migrate_config(interactive=False, quiet=True)
    raw = yaml.load(path.read_text(encoding="utf-8"))

    assert result["failed_step"] == 36
    assert "injected migration failure" in result["failed_warning"]
    assert raw["_config_version"] == 35
    assert raw["display"]["background_process_notifications"] == "concise"
    assert raw["delegation"]["max_iterations"] == 50
    assert raw["delegation"]["max_concurrent_children"] == 3
    assert raw["custom_setting"] == "preserved"
    assert len(writes) == 1


def test_side_effects_run_before_the_write_so_a_failed_write_redoes_them_next_pass(tmp_path, monkeypatch):
    """A stamp written before the effects would skip them for good if the process stopped between."""
    import pytest

    path, _writes = _prepare(tmp_path, monkeypatch)
    ran = []
    steps = list(config_migrations.MIGRATIONS)
    original = dict(steps)[36]

    def with_effect(doc, results, quiet):
        original(doc, results, quiet)
        config_migrations._defer(lambda: ran.append(36))

    monkeypatch.setattr(config_migrations, "MIGRATIONS", tuple(
        (version, with_effect if version == 36 else step) for version, step in steps))
    persist = config._persist_migration

    def disk_full(_config):
        raise OSError("No space left on device")

    monkeypatch.setattr(config, "_persist_migration", disk_full)
    with pytest.raises(OSError):
        config.migrate_config(interactive=False, quiet=True)
    assert path.read_text(encoding="utf-8") == OLD_CONFIG
    assert ran == [36]

    monkeypatch.setattr(config, "_persist_migration", persist)
    config.migrate_config(interactive=False, quiet=True)
    assert yaml.load(path.read_text(encoding="utf-8"))["_config_version"] == config.DEFAULT_CONFIG["_config_version"]
    assert ran == [36, 36]


def test_a_step_that_returns_without_saving_leaves_the_document_unchanged(tmp_path, monkeypatch):
    """v17 pops the legacy summary keys and saves only when one held a value: a null-only file stays."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text("_config_version: 16\ncompression:\n  summary_model: null\n", encoding="utf-8")
    config.migrate_config(interactive=False, quiet=True)
    raw = yaml.load(path.read_text(encoding="utf-8"))
    assert raw["compression"] == {"summary_model": None}
    assert raw["_config_version"] == config.DEFAULT_CONFIG["_config_version"]


def test_a_failing_legacy_env_cleanup_still_clears_the_other_variable(tmp_path, monkeypatch):
    """The v13 cleanup tries each dead variable on its own: one failing save leaves the other cleared."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("_config_version: 12\n", encoding="utf-8")
    (tmp_path / ".env").write_text("LLM_MODEL=old-model\nOPENAI_MODEL=old-openai\n", encoding="utf-8")
    save = config.save_env_value

    def refuse_llm_model(name, value, *args, **kwargs):
        if name == "LLM_MODEL":
            raise OSError("refused")
        return save(name, value, *args, **kwargs)

    monkeypatch.setattr(config, "save_env_value", refuse_llm_model)
    config.migrate_config(interactive=False, quiet=True)
    assert config.get_env_value("OPENAI_MODEL") in (None, "")
    assert config.get_env_value("LLM_MODEL") == "old-model"


def test_a_config_edit_made_during_the_env_prompt_survives(tmp_path, monkeypatch):
    """The migrated document is written before the prompts: a write landing while one waits for input
    (another terminal, the gateway) is not overwritten by a document read before it."""
    path, writes = _prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "get_missing_env_vars", lambda required_only=False: [
        {"name": "OPENROUTER_API_KEY", "description": "key", "prompt": "key"}])

    def edit_while_prompting(*_args, **_kwargs):
        raw = config.read_raw_config()
        raw["custom_setting"] = "edited during the prompt"
        config.save_config(raw)
        return True

    monkeypatch.setattr(config, "_prompt_and_save_env", edit_while_prompting)
    config.migrate_config(interactive=True, quiet=True)
    raw = yaml.load(path.read_text(encoding="utf-8"))
    assert raw["custom_setting"] == "edited during the prompt"
    assert raw["_config_version"] == config.DEFAULT_CONFIG["_config_version"]
    assert len(writes) == 2


def test_an_unreadable_config_is_not_migrated(tmp_path, monkeypatch):
    """A read error serves a fallback document; migrating and saving it would replace the user's file."""
    from hermes_cli.config_read_errors import FailedConfigRead

    path, writes = _prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "read_raw_config", lambda: FailedConfigRead(error=OSError("EIO")))
    result = config.migrate_config(interactive=False, quiet=True)
    assert path.read_text(encoding="utf-8") == OLD_CONFIG
    assert writes == []
    assert any("could not be read" in w for w in result["warnings"])
    assert result["not_written"]


def test_a_save_landing_during_the_ladder_is_not_overwritten(tmp_path, monkeypatch, capsys):
    """The write carries the document read at the start: a file changed since is left alone, and
    the next pass migrates it."""
    path, _writes = _prepare(tmp_path, monkeypatch)
    steps = list(config_migrations.MIGRATIONS)
    original = dict(steps)[36]

    def concurrent_save(doc, results, quiet):
        original(doc, results, quiet)
        raw = config.read_raw_config()
        raw["custom_setting"] = "saved mid-migration"
        config.save_config(raw)

    monkeypatch.setattr(config_migrations, "MIGRATIONS", tuple(
        (version, concurrent_save if version == 36 else step) for version, step in steps))
    result = config.migrate_config(interactive=False, quiet=False)
    raw = yaml.load(path.read_text(encoding="utf-8"))
    assert raw["custom_setting"] == "saved mid-migration"
    assert raw["_config_version"] == 34
    assert "Config version:" not in capsys.readouterr().out
    assert any("changed while it was being migrated" in w for w in result["warnings"])
    assert result["not_written"]

    monkeypatch.setattr(config_migrations, "MIGRATIONS", tuple(steps))
    config.migrate_config(interactive=False, quiet=True)
    raw = yaml.load(path.read_text(encoding="utf-8"))
    assert raw["custom_setting"] == "saved mid-migration"
    assert raw["_config_version"] == config.DEFAULT_CONFIG["_config_version"]


def test_a_save_from_another_thread_waits_out_the_write(tmp_path, monkeypatch):
    """A save from this process cannot land between the pre-write re-read and the write."""
    import threading

    path, _writes = _prepare(tmp_path, monkeypatch)
    reread = config.read_raw_config_readonly
    savers = []

    about_to_save = threading.Event()

    def save_from_another_thread():
        about_to_save.set()
        raw = dict(config.read_raw_config())
        raw["custom_setting"] = "saved by another thread"
        config.save_config(raw)

    def reread_then_race():
        current = reread()
        if not savers:
            savers.append(threading.Thread(target=save_from_another_thread))
            savers[0].start()
            assert about_to_save.wait(5)
            savers[0].join(2)  # without the lock the save finishes here, inside the gap
        return current

    monkeypatch.setattr(config, "read_raw_config_readonly", reread_then_race)
    config.migrate_config(interactive=False, quiet=True)
    savers[0].join(5)
    assert not savers[0].is_alive()
    assert yaml.load(path.read_text(encoding="utf-8"))["custom_setting"] == "saved by another thread"
