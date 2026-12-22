"""``hermes vault add`` with its input closed (cron, ``</dev/null``, a short pipe)."""

import builtins
import getpass
from types import SimpleNamespace

import pytest

from agent.vault_store import get_vault_store
from hermes_cli import vault as vault_mod


@pytest.mark.parametrize("answers", [[], ["login", "GitHub", "https://github.com", "email", "me@example.com"]])
def test_input_that_ends_early_fails_without_storing(answers, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    replies = iter(answers)

    def _read(_prompt=""):
        try:
            return next(replies)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(builtins, "input", _read)
    monkeypatch.setattr(getpass, "getpass", _read)

    with pytest.raises(SystemExit) as stop:
        vault_mod.vault_command(SimpleNamespace(kind=None, _vault_handler=vault_mod._cmd_add))

    assert stop.value.code == 1
    assert "nothing was stored" in " ".join(capsys.readouterr().out.split())
    assert get_vault_store().list_items() == []
