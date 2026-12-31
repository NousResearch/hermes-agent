"""``save_env_value`` leaves one assignment of the key, the one that loads, and touches nothing else."""

import pytest

from hermes_cli.config import load_env, save_env_value

_PEM = 'PEM="-----BEGIN-----\nOPENROUTER_API_KEY=inside\n  indented  \n-----END-----"\n'


@pytest.mark.parametrize("before, after", [
    # The loader is last-wins, so a later stale line would shadow the saved value (#8270).
    ("FOO=top\nOPENROUTER_API_KEY=first\nBAR=middle\nexport\tOPENROUTER_API_KEY=stale\n",
     "FOO=top\nOPENROUTER_API_KEY=winner\nBAR=middle\n"),
    # A look-alike line inside another key's multi-line value is that value's text, not an assignment.
    (f"# OPENROUTER_API_KEY=note\n{_PEM}\nOPENROUTER_API_KEY=old\n  # kept\nOPENROUTER_API_KEY=stale\n",
     f"# OPENROUTER_API_KEY=note\n{_PEM}\nOPENROUTER_API_KEY=winner\n  # kept\n"),
    (_PEM, f"{_PEM}OPENROUTER_API_KEY=winner\n"),
    # The key's own multi-line value goes whole.
    ('OPENROUTER_API_KEY="one\ntwo"\nBAR=x\n', "OPENROUTER_API_KEY=winner\nBAR=x\n"),
    # An unclosed quote hides the duplicate after it until its own line is gone.
    (f'{_PEM}OPENROUTER_API_KEY="oops\nOPENROUTER_API_KEY="stale"\nBAR=x\n', f"{_PEM}OPENROUTER_API_KEY=winner\nBAR=x\n"),
], ids=["duplicates", "beside-a-multi-line-value", "only-inside-a-value", "its-own-multi-line-value", "unclosed-quote"])
def test_save_replaces_whole_assignments_and_keeps_every_other_byte(tmp_path, monkeypatch, before, after):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    env_file = tmp_path / ".env"
    env_file.write_bytes(before.encode())

    save_env_value("OPENROUTER_API_KEY", "winner")

    assert env_file.read_bytes().decode() == after
    assert load_env()["OPENROUTER_API_KEY"] == "winner"


@pytest.mark.parametrize("windows, left", [(True, ""), (False, "openrouter_api_key=other\n")])
def test_a_name_in_another_case_is_the_same_key_only_on_windows(tmp_path, monkeypatch, windows, left):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setattr("hermes_cli.config._IS_WINDOWS", windows)
    env_file = tmp_path / ".env"
    env_file.write_bytes(f"{_PEM}OPENROUTER_API_KEY=old\nopenrouter_api_key=other\n".encode())

    save_env_value("OPENROUTER_API_KEY", "winner")

    assert env_file.read_bytes().decode() == f"{_PEM}OPENROUTER_API_KEY=winner\n{left}"
