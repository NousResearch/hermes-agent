"""``/reload`` (``reload_env``) and keys the process was launched with (#69738).

A container supplies credentials as process environment (``docker run -e``, compose ``env_file``),
never in ``~/.hermes/.env``. ``/reload`` drops a known key missing from ``.env`` only when ``.env`` or
the running process put it there, so the launch environment survives a reload.
"""

import os

from hermes_cli import env_loader
from hermes_cli.config import get_env_path, reload_env


def test_reload_keeps_launch_env_and_drops_what_the_process_set_later(monkeypatch):
    monkeypatch.setattr(env_loader, "_LAUNCH_ENVIRON", None, raising=False)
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
