"""``/reload`` (``reload_env``) and keys the process was launched with (#69738).

A container supplies credentials as process environment (``docker run -e``, compose ``env_file``),
never in ``~/.hermes/.env``. ``/reload`` drops a known key missing from ``.env`` only when ``.env`` or
the running process put it there, so the launch environment survives a reload.
"""

import os

from hermes_cli import env_loader
from hermes_cli.config import get_env_path, reload_env, save_env_value


def test_reload_keeps_launch_env_and_drops_what_the_process_set_later(monkeypatch):
    monkeypatch.setattr(env_loader, "_LAUNCH_ENVIRON", None, raising=False)
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", set())
    monkeypatch.setenv("API_SERVER_KEY", "from-docker-run-e")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_launch\u200b")  # the load strips the zero-width space
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    env_path = get_env_path()
    env_path.write_text("TELEGRAM_BOT_TOKEN=from-file\n", encoding="utf-8")
    env_loader.load_hermes_dotenv(hermes_home=env_path.parent)  # process start
    assert os.environ["TELEGRAM_BOT_TOKEN"] == "from-file"
    assert os.environ["GITHUB_TOKEN"] == "ghp_launch"

    monkeypatch.setenv("OPENAI_API_KEY", "set-after-start")
    env_path.write_text("", encoding="utf-8")  # the user deletes the .env line

    reload_env()

    assert os.environ.get("API_SERVER_KEY") == "from-docker-run-e"
    assert os.environ.get("GITHUB_TOKEN") == "ghp_launch"
    assert "TELEGRAM_BOT_TOKEN" not in os.environ
    assert "OPENAI_API_KEY" not in os.environ

    # The launch value written to .env unchanged (a save, or a hand edit /reload reads) is .env's from then
    # on: deleting that line drops it, as it would had the line been there at startup.
    save_env_value("API_SERVER_KEY", "from-docker-run-e")
    env_path.write_text(env_path.read_text(encoding="utf-8") + "GITHUB_TOKEN=ghp_launch\n", encoding="utf-8")
    reload_env()
    env_path.write_text("", encoding="utf-8")
    reload_env()

    assert "API_SERVER_KEY" not in os.environ
    assert "GITHUB_TOKEN" not in os.environ


def test_reload_drops_a_deleted_line_the_launch_env_inherited_from_a_parent_load(monkeypatch):
    """The ``hermes --tui`` gateway child starts with every ``.env`` value already in its environment
    (the parent loaded the file); a line the user deletes must still leave on ``/reload``."""
    monkeypatch.setattr(env_loader, "_LAUNCH_ENVIRON", None, raising=False)
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", set())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-revoked-1234")  # inherited from the parent's .env load
    monkeypatch.setenv("API_SERVER_KEY", "from-docker-run-e")  # never in .env
    env_path = get_env_path()
    env_path.write_text("OPENAI_API_KEY=sk-revoked-1234\n", encoding="utf-8")
    env_loader.load_hermes_dotenv(hermes_home=env_path.parent)  # the child's own start

    env_path.write_text("", encoding="utf-8")  # the user deletes the line
    reload_env()

    assert "OPENAI_API_KEY" not in os.environ
    assert os.environ.get("API_SERVER_KEY") == "from-docker-run-e"
