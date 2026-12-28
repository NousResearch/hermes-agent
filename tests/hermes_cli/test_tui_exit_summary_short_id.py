"""The TUI exit epilogue names a canonical session as compactly as main did (PR #106742 row 36).

Main printed ``hermes --tui --resume 20261012_185208_a67483`` (22 chars). A canonical local session is
keyed ``local-`` + 64 hex (70 chars); the epilogue prints its unique 22-char prefix, and ``--resume``
accepts that prefix back.
"""
import pytest

DATED_LABEL = "f9548451"


def _seed(home, sid, tokens=(300, 60)):
    from persistence.conversation.usage import TokenCounts, UsageDelta
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, sid, 'tui')
        seed_messages(store, sid, {'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'})
        store.usage.queue_usage(sid, UsageDelta(tokens=TokenCounts(input_tokens=tokens[0], output_tokens=tokens[1])))
        store.usage.flush_usage()


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / '.hermes'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    return home


def test_epilogue_prints_short_resume_id_for_canonical_session(home, capsys):
    from hermes_cli.main_tui_launch import _print_tui_exit_summary
    sid = 'local-' + 'ab12cd34ef56a7b8' + '0' * 48
    _seed(home, sid)
    _print_tui_exit_summary(sid)
    out = capsys.readouterr().out
    short = sid[:22]
    assert f'hermes --tui --resume {short}\n' in out
    assert sid not in out
    assert 'Tokens:         360 (in 300, out 60' in out


def test_short_id_resumes_the_session(home):
    from hermes_cli.main import _resolve_session_by_name_or_id
    sid = 'local-' + 'ab12cd34ef56a7b8' + '0' * 48
    _seed(home, sid)
    assert _resolve_session_by_name_or_id(sid[:22]) == sid


def test_ambiguous_prefix_falls_back_to_full_id(home, capsys):
    from hermes_cli.main import _resolve_session_by_name_or_id
    from hermes_cli.main_tui_launch import _print_tui_exit_summary
    a = 'local-' + 'ab12cd34ef56a7b8' + '0' * 48
    b = 'local-' + 'ab12cd34ef56a7b8' + '1' * 48
    _seed(home, a)
    _seed(home, b)
    _print_tui_exit_summary(a)
    assert f'hermes --tui --resume {a}\n' in capsys.readouterr().out
    assert _resolve_session_by_name_or_id(a[:22]) is None


def test_stored_ids_print_unchanged(home, capsys):
    from hermes_cli.main_tui_launch import _print_tui_exit_summary
    _seed(home, '20261012_185208_a67483')
    _print_tui_exit_summary('20261012_185208_a67483')
    assert 'hermes --tui --resume 20261012_185208_a67483\n' in capsys.readouterr().out


def test_branch_child_epilogue_counts_the_branched_conversation(home, capsys):
    """Main's epilogue after /branch reported the conversation's tokens (it still named the parent);
    the canonical child is named, and its total includes the branch it was cut from."""
    import json
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from hermes_cli.main_tui_launch import _print_tui_exit_summary
    parent = 'local-' + '1' * 64
    child = 'local-' + '2' * 64
    _seed(home, parent, tokens=(300, 60))
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, child, 'tui', model_config={'_branched_from': parent}, parent_session_id=parent)
        seed_messages(store, child, {'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'})
    _print_tui_exit_summary(child)
    out = capsys.readouterr().out
    assert f'--resume {child[:22]}' in out
    assert 'Tokens:         360 (in 300, out 60' in out


def test_banner_label_resumes_the_session(home):
    """The banner prints 8 characters: an id's first digits, or a digest of a dated id (``sessionLabel.ts``)."""
    from hermes_cli.main import _resolve_session_by_name_or_id
    local, dated = 'local-ff50b72d' + '0' * 56, '20261012_134501_abcdef'
    _seed(home, local)
    _seed(home, dated)
    assert _resolve_session_by_name_or_id('ff50b72d') == local
    assert _resolve_session_by_name_or_id(DATED_LABEL) == dated
    # ``-c NAME --create-if-missing`` makes that title, and a date is no short id of the sessions made that day.
    assert _resolve_session_by_name_or_id('ff50b72d', creating=True) is None
    assert _resolve_session_by_name_or_id('20261012') is None


def test_label_of_two_sessions_lists_them(home, capsys):
    from argparse import Namespace
    from hermes_cli.main import _resolve_chat_session_args
    a, b = ('local-ff50b72d' + fill * 56 for fill in '01')
    _seed(home, a)
    _seed(home, b)
    with pytest.raises(SystemExit):
        _resolve_chat_session_args(Namespace(resume='ff50b72d', continue_last=None), use_tui=False)
    err = capsys.readouterr().err
    assert a in err and b in err
