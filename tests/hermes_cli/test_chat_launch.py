"""``hermes_cli.chat_launch``: what a plugin's own chat launcher calls around its client process."""
import json
import os
import subprocess

import pytest

from hermes_cli.main import PROJECT_ROOT
from tests.fixtures.child_env import hermes_child_env


def test_exit_summary_names_the_launchers_command(tmp_path, monkeypatch, capsys):
    from hermes_cli.chat_launch import print_exit_summary
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    home = tmp_path / '.hermes'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, '20261110_120000_abc123', 'tui', title='Demo chat')
        seed_messages(db, '20261110_120000_abc123', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})
        seed_session(db, '20261110_120001_empty0', 'tui')

    print_exit_summary('20261110_120000_abc123', command='hermes demo')
    out = capsys.readouterr().out
    assert '  hermes demo --resume 20261110_120000_abc123\n' in out
    assert '  hermes demo -c "Demo chat"\n' in out
    assert '--tui' not in out

    print_exit_summary('20261110_120001_empty0', command='hermes demo')
    assert capsys.readouterr().out == ''


def test_exit_summary_prints_cost_line_when_priced(tmp_path, monkeypatch, capsys):
    from hermes_cli.chat_launch import print_exit_summary
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session, seed_usage
    home = tmp_path / '.hermes'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, '20261110_120000_priced', 'tui', title='Priced chat')
        seed_messages(db, '20261110_120000_priced', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})
        seed_usage(db, '20261110_120000_priced', estimated_cost_usd=0.0046, cost_status='estimated',
                   model='metered-model')
        seed_session(db, '20261110_120000_actual', 'tui', title='Actual chat')
        seed_messages(db, '20261110_120000_actual', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})
        seed_usage(db, '20261110_120000_actual', actual_cost_usd=1.2345, cost_status='actual',
                   model='metered-model')
        seed_session(db, '20261110_120000_subcent', 'tui', title='Sub-cent settled chat')
        seed_messages(db, '20261110_120000_subcent', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})
        seed_usage(db, '20261110_120000_subcent', actual_cost_usd=0.00003, cost_status='actual',
                   model='metered-model')
        seed_session(db, '20261110_120000_unknown', 'tui', title='Unknown status chat')
        seed_messages(db, '20261110_120000_unknown', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})
        seed_usage(db, '20261110_120000_unknown', estimated_cost_usd=0.0046, cost_status='unknown',
                   model='metered-model')
        seed_session(db, '20261110_120000_acctfree', 'tui', title='Accounted unpriced chat')
        seed_messages(db, '20261110_120000_acctfree', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})
        seed_usage(db, '20261110_120000_acctfree', input_tokens=100, output_tokens=5,
                   model='sub-model')
        seed_session(db, '20261110_120000_included', 'tui', title='Included chat')
        seed_messages(db, '20261110_120000_included', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})
        seed_usage(db, '20261110_120000_included', input_tokens=100, estimated_cost_usd=0.0,
                   cost_status='included', model='sub-model')
        seed_session(db, '20261110_120000_branchparent', 'tui', title='Branch parent')
        seed_messages(db, '20261110_120000_branchparent', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})
        seed_usage(db, '20261110_120000_branchparent', estimated_cost_usd=0.002,
                   model='metered-model')
        seed_session(db, '20261110_120000_branchchild', 'tui', title='Branch child',
                     model_config={'_branched_from': '20261110_120000_branchparent'})
        seed_messages(db, '20261110_120000_branchchild', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})
        seed_usage(db, '20261110_120000_branchchild', estimated_cost_usd=0.0026,
                   model='metered-model')
        seed_session(db, '20261110_120000_unpriced', 'tui', title='Unpriced chat')
        seed_messages(db, '20261110_120000_unpriced', {'role': 'user', 'content': 'q'},
                      {'role': 'assistant', 'content': 'a'})

    print_exit_summary('20261110_120000_priced', command='hermes demo')
    out = capsys.readouterr().out
    assert 'Cost (est.):    ~$0.0046\n' in out

    print_exit_summary('20261110_120000_actual', command='hermes demo')
    out = capsys.readouterr().out
    assert 'Cost:           $1.23\n' in out
    assert 'Cost (est.)' not in out

    # A settled total below $0.00005 would render "$0.0000" at 4 dp — print "$<0.0001"
    # instead (the settled mirror of format_cost_label's sub-cent guard).
    print_exit_summary('20261110_120000_subcent', command='hermes demo')
    out = capsys.readouterr().out
    assert 'Cost:           $<0.0001\n' in out

    # A stale unknown status that still carries an amount still shows as an estimate.
    print_exit_summary('20261110_120000_unknown', command='hermes demo')
    out = capsys.readouterr().out
    assert 'Cost (est.):    ~$0.0046\n' in out

    # Accounted usage the router never priced: the rollup sums it to 0.0 — no line, never
    # a fabricated $0.00.
    print_exit_summary('20261110_120000_acctfree', command='hermes demo')
    out = capsys.readouterr().out
    assert 'Cost' not in out
    assert 'Tokens:' in out

    # Subscription-included usage (cost 0.0, status "included"): no line either.
    print_exit_summary('20261110_120000_included', command='hermes demo')
    out = capsys.readouterr().out
    assert 'Cost' not in out

    # A /branch child's cost sums its branch lineage — the same rows the Tokens line sums
    # (the copied history was billed on the ancestors): parent ~$0.0020 + child ~$0.0026.
    print_exit_summary('20261110_120000_branchparent', command='hermes demo')
    assert 'Cost (est.):    ~$0.0020\n' in capsys.readouterr().out
    print_exit_summary('20261110_120000_branchchild', command='hermes demo')
    out = capsys.readouterr().out
    assert 'Cost (est.):    ~$0.0046\n' in out

    # An unpriced session (subscription route, legacy rows) prints no cost line at all —
    # never a fabricated $0.00.
    print_exit_summary('20261110_120000_unpriced', command='hermes demo')
    out = capsys.readouterr().out
    assert 'Cost' not in out
    assert 'Tokens:' in out  # the rest of the summary is unaffected


def test_hermes_command_runs_this_install_without_pythonpath(tmp_path):
    from hermes_cli.chat_launch import hermes_command
    home = tmp_path / '.hermes'
    home.mkdir()
    (home / 'config.yaml').write_text('updates:\n  check: false\n', encoding='utf-8')
    env = hermes_child_env(('PATH',), HERMES_HOME=str(home), HOME=str(tmp_path))
    child = subprocess.run(hermes_command(['--version']), env=env, cwd=str(tmp_path), capture_output=True,
                           text=True, timeout=60, check=False)
    assert child.returncode == 0, child.stderr
    assert child.stdout.startswith('Hermes Agent v')
    assert f'Install directory: {PROJECT_ROOT}\n' in child.stdout


@pytest.mark.platforms('windows')  # only Windows publishes the launcher as hermes.exe or hermes.cmd
def test_hermes_command_starts_with_a_file_windows_can_start(tmp_path, monkeypatch):
    from hermes_cli import main
    from hermes_cli.chat_launch import hermes_command
    store = tmp_path / 'store'
    python = store / 'py' / 'python.exe'
    python.parent.mkdir(parents=True)
    python.write_bytes(b'')
    (store / 'facts.json').write_text(json.dumps({'packages': {'python': {'entry': 'py'}}}), encoding='utf-8')
    monkeypatch.setenv('HERMES_RUNTIME_DIR', str(store))
    launchers = tmp_path / 'install' / '.hermes' / 'bin'
    launchers.mkdir(parents=True)
    monkeypatch.setattr(main, 'PROJECT_ROOT', tmp_path / 'install')

    # Only the batch fallback is published: no child process starts it without a shell.
    (launchers / 'hermes.cmd').write_text('@echo off\r\n', encoding='utf-8')
    command = hermes_command(['--version'])
    assert os.path.samefile(command[0], python)
    assert command[-1] == '--version'

    (launchers / 'hermes.exe').write_bytes(b'MZ')
    command = hermes_command(['--version'])
    assert os.path.samefile(command[0], launchers / 'hermes.exe')
    assert command[1:] == ['--version']
