"""``terminal.memory_limit_mb`` caps a foreground local command and everything it starts; unset, nothing is capped."""

import sys

import pytest

from terminal_backends.local import LocalEnvironment

pytestmark = pytest.mark.platforms("linux")  # other kernels do not enforce RLIMIT_AS

_BIG, _SMALL = 800, 8  # MiB


def _allocate(tmp_path, monkeypatch, config: str, size_mb: int, *, foreground: bool = True) -> dict:
    """Allocate in a grandchild of the command's shell, under a real config.yaml."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(config, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    script = tmp_path / "allocate.py"
    script.write_text(f"x = bytearray({size_mb} * 1024 * 1024)\nprint('allocated')\n", encoding="utf-8")
    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        return env.execute(f"sh -c '{sys.executable} {script}'", bounded_capture=foreground)
    finally:
        env.cleanup()


def test_command_over_the_limit_fails_and_one_under_it_runs(tmp_path, monkeypatch):
    config = "terminal:\n  memory_limit_mb: 512\n"
    over = _allocate(tmp_path, monkeypatch, config, _BIG)
    assert over["returncode"] != 0 and "MemoryError" in over["output"]
    under = _allocate(tmp_path, monkeypatch, config, _SMALL)
    assert under["returncode"] == 0 and "allocated" in under["output"]


@pytest.mark.parametrize("config", ["terminal: {}\n", "terminal:\n  memory_limit_mb: lots\n"])
def test_unset_or_unreadable_limit_runs_the_command_uncapped(tmp_path, monkeypatch, config):
    result = _allocate(tmp_path, monkeypatch, config, _BIG)
    assert result["returncode"] == 0 and "allocated" in result["output"]


def test_hermes_own_commands_are_not_capped(tmp_path, monkeypatch):
    """File tools and session setup share the shell launcher; a low cap must not break them."""
    result = _allocate(tmp_path, monkeypatch, "terminal:\n  memory_limit_mb: 512\n", _BIG, foreground=False)
    assert result["returncode"] == 0 and "allocated" in result["output"]
