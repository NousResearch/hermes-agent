"""`hermes update --expect-sha`: the run installs exactly the reviewed commit or nothing (#154981)."""
import argparse

import pytest

from hermes_cli import main as cli_main
from hermes_cli.subcommands.update import _full_commit_sha, build_update_parser
from tests.hermes_cli.test_update_target_identity import _publish_stable, git, update_tree


def _on_main(t, monkeypatch, *, fork=False):
    # The fixture's origin is a local path, which _is_fork() reads as a fork; the main-channel
    # cases model the official origin unless a case asks for a fork.
    monkeypatch.setattr('hermes_cli.update_cmd._is_fork', lambda _url: fork)
    git(t.clone, 'checkout', '-q', 'main')
    t.args.channel = 'main'


@pytest.mark.parametrize('pin', ['tip', 'other', 'absent'])
def test_main_channel_installs_only_the_expected_commit(update_tree, pin, capsys, monkeypatch):
    t = update_tree
    _on_main(t, monkeypatch)
    t.args.expect_sha = {'tip': t.newer, 'other': t.wanted, 'absent': 'f' * 40}[pin]
    if pin == 'tip':
        cli_main.cmd_update(t.args)
        request, = t.requests
        assert git(t.clone, 'rev-parse', 'HEAD') == t.newer
        assert request['expected_sha'] == t.newer
        return
    with pytest.raises(SystemExit) as error:
        cli_main.cmd_update(t.args)
    assert error.value.code == 1
    assert t.requests == []
    assert git(t.clone, 'rev-parse', 'HEAD') == t.base  # nothing moved
    out = capsys.readouterr().out
    assert f'not the expected {t.args.expect_sha[:10]}' in out
    assert 'No update was applied' in out


def test_stable_release_must_match_the_expected_commit(update_tree, monkeypatch):
    t = update_tree
    # The fixture's local-path origin reads as a fork: a release target pins the commit and never
    # syncs upstream, so --expect-sha applies there too.
    _publish_stable(monkeypatch, t)
    t.args.expect_sha = t.newer  # reviewed main, but stable resolves the release
    with pytest.raises(SystemExit):
        cli_main.cmd_update(t.args)
    assert t.requests == []
    assert git(t.clone, 'rev-parse', 'HEAD') == t.base

    t.args.expect_sha = t.wanted
    cli_main.cmd_update(t.args)
    request, = t.requests
    assert git(t.clone, 'rev-parse', 'HEAD') == t.wanted
    assert request['expected_sha'] == t.wanted


def test_fork_main_with_upstream_sync_refuses_before_any_write(update_tree, monkeypatch):
    t = update_tree
    _on_main(t, monkeypatch, fork=True)
    t.args.expect_sha = t.newer
    with pytest.raises(SystemExit):
        cli_main.cmd_update(t.args)
    assert t.requests == []
    assert git(t.clone, 'rev-parse', 'HEAD') == t.base


def test_without_the_flag_nothing_changes(update_tree, monkeypatch):
    t = update_tree
    _on_main(t, monkeypatch)
    cli_main.cmd_update(t.args)  # args carry no expect_sha attribute at all
    assert git(t.clone, 'rev-parse', 'HEAD') == t.newer


@pytest.mark.parametrize('value,ok', [('A' * 40, True), ('a' * 39, False), ('origin/main', False),
                                      ('g' * 40, False), (' ' + 'b' * 40 + ' ', True)])
def test_expect_sha_accepts_only_full_commit_ids(value, ok):
    if ok:
        assert _full_commit_sha(value) == value.strip().lower()
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            _full_commit_sha(value)


def test_parser_exposes_expect_sha():
    parser = argparse.ArgumentParser()
    build_update_parser(parser.add_subparsers(), cmd_update=lambda _args: None)
    assert parser.parse_args(['update', '--expect-sha', 'c' * 40]).expect_sha == 'c' * 40
    assert parser.parse_args(['update']).expect_sha is None
