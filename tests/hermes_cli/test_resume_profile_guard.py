"""A resume never attaches to another profile's session (#157267).

Sessions live in per-profile stores and ``main._resolve_last_session`` reads the active profile's
store only. On a workspace two profiles worked in, ``hermes -c`` / ``--resume latest`` without
``-p`` continued the active profile's task although the workspace's newest session belonged to a
sibling profile, and ``-c <title>`` / ``--resume <id>`` for a sibling's session reported "No
session found". Both now fail loudly on stderr (exit 1), naming the owning profile and the
command that reaches it. A profile named with ``-p`` or pinned via ``HERMES_HOME`` is the user's
own choice and is never second-guessed.
"""

from argparse import Namespace

import pytest

NEWEST = 9000.0
OLDER = 100.0


@pytest.fixture
def two_profiles(tmp_path, monkeypatch):
    """``default`` as the active profile, ``coder`` beside it; each holds one CLI session in the
    same repo, default's older than coder's. ``hermes -c`` in that repo resolves inside default."""
    from pathlib import Path

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session

    repo = tmp_path / "repo"
    repo.mkdir()
    for name, sid, started, title in (
        ("default", "default_sid", OLDER, None),
        ("coder", "coder_sid", NEWEST, "Coder task"),
    ):
        profile_home = home if name == "default" else home / "profiles" / name
        profile_home.mkdir(parents=True)  # a named home is never created implicitly (#94590)
        with open_persistence(profile_scope(home=profile_home)) as store:
            seed_session(store, sid, "cli", cwd=str(repo), git_repo_root=str(repo), title=title)
            seed_messages(store, sid, {"role": "user", "content": f"{name} work"})
            raw_holder(store)._execute_write(lambda conn, sid=sid, started=started: conn.execute(
                "UPDATE sessions SET started_at=? WHERE id=?", (started, sid),
            ))

    import hermes_cli.main as main_mod

    monkeypatch.setattr(main_mod, "_resolve_workspace_key", lambda: str(repo))
    monkeypatch.setattr(main_mod, "get_hermes_home", lambda: home)
    monkeypatch.setattr(main_mod, "_explicit_cli_profile", None)
    return main_mod


def test_bare_resume_refuses_when_a_sibling_profile_is_newer_here(two_profiles, capsys):
    """``hermes -c`` with the profile implicit stops and names the sibling that is newest here."""
    with pytest.raises(SystemExit) as excinfo:
        two_profiles._latest_session_id(use_tui=False)
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "coder" in err
    assert "default" in err
    assert "hermes -p coder -c" in err


def test_explicit_pin_disables_the_check(two_profiles, monkeypatch):
    """``-p default`` is the user's own choice: the same workspace keeps resolving to default."""
    monkeypatch.setattr(two_profiles, "_explicit_cli_profile", "default")
    assert two_profiles._latest_session_id(use_tui=False) == "default_sid"


def test_named_resume_of_a_sibling_session_names_the_owner(two_profiles, capsys):
    """``--resume <title-only-in-coder>`` names coder instead of reporting no session."""
    args = Namespace(
        in_dir=None, resume="Coder task", continue_last=None, worktree=False, no_restore_cwd=True,
    )
    with pytest.raises(SystemExit) as excinfo:
        two_profiles._resolve_chat_session_args(args, use_tui=False)
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "belongs to profile 'coder'" in err
    assert "hermes -p coder --resume 'Coder task'" in err


def test_named_resume_of_an_unknown_title_still_reports_missing(two_profiles, capsys):
    """A ``-c`` name no profile holds keeps the plain "No session found" miss; the check stays silent."""
    args = Namespace(
        continue_last="no such session", resume=None, create_if_missing=False,
        in_dir=None, worktree=False, no_restore_cwd=True,
    )
    with pytest.raises(SystemExit):
        two_profiles._resolve_continue_arg(args, use_tui=False)
    err = capsys.readouterr().err
    assert "No session found matching 'no such session'" in err
    assert "belongs to profile" not in err
