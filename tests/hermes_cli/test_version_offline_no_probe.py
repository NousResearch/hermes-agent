"""A version query is local; remote update probes require explicit intent."""
from unittest.mock import Mock

import pytest

from hermes_cli import _startup_fast, source_check
from hermes_cli.config import recommended_update_command


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_fast_version_does_not_probe_updates(monkeypatch, capsys, flag):
    assert callable(recommended_update_command)
    probe = Mock(return_value={"behind": 0})
    monkeypatch.setattr(source_check, "check_for_updates", probe)
    monkeypatch.setattr(_startup_fast, "container_mode_may_be_active", lambda: False)

    assert _startup_fast.try_fast_version([flag])
    assert "Python:" in capsys.readouterr().out
    probe.assert_not_called()


def test_explicit_version_update_status_still_available(monkeypatch, capsys):
    probe = Mock(return_value={"behind": 0})
    monkeypatch.setattr(source_check, "check_for_updates", probe)

    _startup_fast.print_fast_version_info(check_updates=True)

    probe.assert_called_once_with(passive=True)
    assert "Up to date" in capsys.readouterr().out


def test_parsed_and_repl_version_do_not_probe_updates(monkeypatch, capsys):
    from hermes_cli import main
    from hermes_cli.cli_loops_mixin import CLILoopsMixin

    probe = Mock(return_value={"behind": 0})
    monkeypatch.setattr(source_check, "check_for_updates", probe)
    main.cmd_version(None)
    CLILoopsMixin._cmd_version(None, "/version")

    assert capsys.readouterr().out.count("Python:") == 2
    probe.assert_not_called()
