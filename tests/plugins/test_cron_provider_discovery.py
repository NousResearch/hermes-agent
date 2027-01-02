"""User-installed cron scheduler providers are discovered by a text sniff of
``__init__.py`` (#163966): a long module docstring must not hide the provider,
whose ``register_cron_scheduler`` call sits at the bottom of the module."""

from pathlib import Path
from textwrap import dedent

_SCHEDULER_SRC = dedent("""
    from cron.scheduler_provider import CronScheduler

    class DemoScheduler(CronScheduler):
        @property
        def name(self):
            return "cron_documented"

        def start(self, stop_event, *, adapters=None, loop=None, interval=60):
            return None

    def register(ctx):
        ctx.register_cron_scheduler(DemoScheduler())
""")


def test_user_provider_with_long_docstring_is_discovered(tmp_path: Path, monkeypatch):
    prose = "documented scheduler notes. " * 400  # ~11 KB of module docstring
    provider_dir = tmp_path / "plugins" / "cron_documented"
    provider_dir.mkdir(parents=True)
    (provider_dir / "__init__.py").write_text(
        '"""' + prose + '\n"""\n' + _SCHEDULER_SRC
    )
    (tmp_path / "plugins" / "notes").mkdir()  # unrelated user plugin: never a provider
    (tmp_path / "plugins" / "notes" / "__init__.py").write_text(
        "def register(ctx): pass\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    from plugins.cron_providers import _user_provider_dirs, find_provider_dir

    found = find_provider_dir("cron_documented")
    assert found is not None and found.name == "cron_documented"
    assert "cron_documented" in {p.name for p in _user_provider_dirs()}
    assert find_provider_dir("notes") is None
