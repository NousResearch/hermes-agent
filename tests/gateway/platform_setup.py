"""I/O seams shared by the platform setup wizard tests."""

from hermes_cli import config, setup


def patch_setup_env_reader(monkeypatch, existing):
    # The plugin reads config directly; the shared reconfigure gate uses setup's re-export.
    # Import both before patching so setup never caches a test double on its first import.
    monkeypatch.setattr(config, "get_env_value", existing.get)
    monkeypatch.setattr(setup, "get_env_value", existing.get)
