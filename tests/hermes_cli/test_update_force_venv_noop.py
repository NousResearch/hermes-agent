"""``hermes update --force-venv`` is a compatibility no-op and must say so (#124907).

The flag is still parsed for old Windows scripts, but the venv-holder refusal it was documented to
bypass is retired (``tests/hermes_cli/test_update_venv_holder_retirement.py`` pins the tripwires), so
nothing reads it. The help text and a one-line notice on a real apply keep an operator from
believing a guard was bypassed. ``--force`` is NOT covered by the notice: on Linux/macOS it still
stops the owned gateways at once (``update_cmd_force_stop``).
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_cli import main, update_cmd, update_cmd_windows
from hermes_cli.subcommands.update import build_update_parser

NOTICE = "--force-venv is accepted for compatibility and currently does nothing"


def _update_help(capsys) -> str:
    parser = argparse.ArgumentParser(prog="hermes")
    build_update_parser(parser.add_subparsers(), cmd_update=lambda args: None)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["update", "--help"])
    assert exc.value.code == 0
    return capsys.readouterr().out


def _flag_help(text: str, flag: str) -> str:
    """The wrapped help paragraph of ``flag`` (an option line) up to the next option."""
    marker = f"\n  {flag} "
    start = text.index(marker)
    end = text.find("\n  --", start + len(marker))
    return text[start:end if end != -1 else len(text)]


def test_force_venv_help_states_the_noop(capsys):
    help_text = _flag_help(_update_help(capsys), "--force-venv")
    assert "currently a no-op" in help_text
    assert "mutate the venv" not in help_text
    assert "--list-venv-holders" in help_text


def test_force_help_no_longer_advertises_force_venv_as_a_guard_bypass(capsys):
    help_text = _flag_help(_update_help(capsys), "--force")
    assert "see --force-venv" not in help_text
    assert "venv-process guard" not in help_text
    # --force keeps its live Linux/macOS semantics in the help text.
    assert "stop every gateway this update owns NOW" in help_text


@pytest.mark.parametrize(
    "force,force_venv,expects_notice",
    [(False, True, True), (False, False, False), (True, False, False)],
)
def test_force_venv_notice_only_on_a_real_apply(monkeypatch, tmp_path, capsys, force, force_venv, expects_notice):
    from hermes_cli import update_inventory, update_owning_install

    class ReachedCheckout(BaseException):
        pass

    reached = []
    forbidden = Mock(side_effect=AssertionError("update called a retired holder gate"))
    # The sandbox root is not the shared interpreter's own checkout: pin the ownership seam so the
    # command under test never hands the real owner's CLI this process's argv.
    monkeypatch.setattr(update_owning_install, "owning_install_root", lambda project_root: None)
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(main, "_update_preflight_handled", lambda args: False)
    monkeypatch.setattr(main, "_install_hangup_protection", lambda **kwargs: None)
    monkeypatch.setattr(main, "_finalize_update_output", lambda token: None)
    monkeypatch.setattr(update_inventory, "collect_runtime_inventory", lambda: update_inventory.UpdatePlan())
    monkeypatch.setattr(main, "_run_pre_update_backup", lambda args: reached.append("backup"))
    monkeypatch.setattr(main, "_pause_windows_gateways_for_update", lambda: reached.append("pause"))
    monkeypatch.setattr(main, "_desktop_packaged_executable", lambda root: None)
    monkeypatch.setattr(main, "_desktop_dist_exists", lambda root: False)
    monkeypatch.setattr(update_cmd_windows, "_detect_venv_python_processes", forbidden)

    def prepare_checkout(**_):
        reached.append("checkout")
        raise ReachedCheckout

    monkeypatch.setattr(update_cmd, "_prepare_git_command", prepare_checkout)
    with pytest.raises(ReachedCheckout):
        main.cmd_update(SimpleNamespace(gateway=False, check=False, yes=True, force=force, force_venv=force_venv))
    # The notice never changes what the apply does.
    assert reached == ["backup", "pause", "checkout"]
    forbidden.assert_not_called()
    out = capsys.readouterr().out
    assert (NOTICE in out) is expects_notice
