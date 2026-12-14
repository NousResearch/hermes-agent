"""The dirty-checkout refusal (t_2a9952c2).

A NON-interactive update that finds local source edits must refuse before anything
moves — the old autostash ferried hot-patches onto the new build silently. The refuse
policy is the default; 'stash'/'discard' configs and --keep-stash opt back out.
"""
import pytest
from pathlib import Path

from hermes_cli import main as hermes_main, update_cmd, update_cmd_stash
from tests.hermes_cli.test_update_target_identity import git, update_tree


def _make_dirty(t):
    """A tracked hot-patch plus a stray untracked file on top of main; returns HEAD."""
    git(t.clone, 'checkout', '-q', 'main')
    (t.clone / 'content.txt').write_text('hot-patch\n', encoding='utf-8')
    (t.clone / 'hotpatch-new.py').write_text('print("local")\n', encoding='utf-8')
    return git(t.clone, 'rev-parse', 'HEAD')


@pytest.mark.parametrize('mode_config', [{}, {'non_interactive_local_changes': 'refuse'}])
# health: allow F811 -- pytest injects the imported update_tree fixture by parameter name
def test_update_refuses_dirty_checkout_without_moving_anything(update_tree, monkeypatch, capsys, mode_config):
    # {} proves refuse is the default when the config says nothing at all.
    t = update_tree
    before = _make_dirty(t)
    monkeypatch.setattr(update_cmd, '_updates_config', lambda: mode_config)
    t.args.channel = 'main'
    with pytest.raises(SystemExit) as error:
        hermes_main.cmd_update(t.args)
    assert error.value.code == 1
    out = capsys.readouterr().out
    assert 'Refusing to update' in out
    assert 'updates.non_interactive_local_changes' in out
    # The message lists the dirty PATHS, not counts (card accept: "prints dirty paths").
    assert 'content.txt' in out and 'hotpatch-new.py' in out
    # Nothing moved: no stash entry was created, HEAD is intact, both edits are on disk.
    assert git(t.clone, 'stash', 'list') == ''
    assert git(t.clone, 'rev-parse', 'HEAD') == before
    assert (t.clone / 'content.txt').read_text(encoding='utf-8') == 'hot-patch\n'
    assert (t.clone / 'hotpatch-new.py').exists()
    assert not t.requests


# health: allow F811 -- pytest injects the imported update_tree fixture by parameter name
def test_keep_stash_opts_back_into_the_old_path(update_tree, monkeypatch):
    # An explicit --keep-stash outranks the refuse policy: stash, move, leave parked.
    t = update_tree
    before = _make_dirty(t)
    monkeypatch.setattr(update_cmd, '_updates_config', dict)
    monkeypatch.setattr(hermes_main, '_sync_with_upstream_if_needed',
                        update_cmd._sync_with_upstream_if_needed)
    t.args.channel, t.args.keep_stash = 'main', True
    hermes_main.cmd_update(t.args)
    assert git(t.clone, 'rev-parse', 'HEAD') != before
    assert 'hermes-update-autostash' in git(t.clone, 'stash', 'list')
    assert (t.clone / 'content.txt').read_text(encoding='utf-8') == 'unreleased-main\n'


# health: allow F811 -- pytest injects the imported update_tree fixture by parameter name
def test_refusal_names_the_canonical_clone(update_tree, monkeypatch, capsys):
    # The error is the remedy's UI: it must name the clone the edits belong in.
    t = update_tree
    _make_dirty(t)
    monkeypatch.setattr(update_cmd_stash, '_canonical_clone_dir',
                        lambda git_cmd, root: Path('/home/tester/repos/elight/hermes-agent'))
    monkeypatch.setattr(update_cmd, '_updates_config', dict)
    t.args.channel = 'main'
    with pytest.raises(SystemExit) as error:
        hermes_main.cmd_update(t.args)
    assert error.value.code == 1
    out = capsys.readouterr().out
    assert 'Refusing to update' in out
    assert '/home/tester/repos/elight/hermes-agent' in out


@pytest.mark.parametrize('url,slug', [
    ('https://github.com/elight/hermes-agent.git', 'elight/hermes-agent'),
    ('https://github.com/elight/hermes-agent', 'elight/hermes-agent'),
    ('https://github-enterprise.example.com/team/hermes.fork.git', 'team/hermes.fork'),
    ('git@github.com:elight/hermes-agent.git', 'elight/hermes-agent'),
    ('ssh://git@github.com/elight/hermes-agent', 'elight/hermes-agent'),
])
def test_canonical_clone_dir_is_derived_from_the_origin_url(tmp_path, monkeypatch, url, slug):
    # Fleet convention ~/repos/<org>/<repo>, derived (never hardcoded) from the remote form at hand.
    root = tmp_path / 'checkout'
    root.mkdir()
    git(root, 'init', '-q')
    git(root, 'remote', 'add', 'origin', url)
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))  # Path.home() on Windows
    assert update_cmd_stash._canonical_clone_dir(['git'], root) == home / 'repos' / slug


def test_canonical_clone_dir_without_origin_says_nothing(tmp_path):
    # No remote to read: the refusal keeps its generic guidance instead of inventing a path.
    root = tmp_path / 'checkout'
    root.mkdir()
    git(root, 'init', '-q')
    assert update_cmd_stash._canonical_clone_dir(['git'], root) is None


# health: allow F811 -- pytest injects the imported update_tree fixture by parameter name
def test_refusal_collapses_a_long_dirty_list(update_tree, monkeypatch, capsys):
    # Up to _REFUSE_PATH_LIMIT paths are listed one per line; the tail becomes "… and N more".
    t = update_tree
    before = _make_dirty(t)
    for i in range(20):
        (t.clone / f'f{i:02d}-hotpatch.py').write_text('print("local")\n', encoding='utf-8')
    monkeypatch.setattr(update_cmd, '_updates_config', dict)
    t.args.channel = 'main'
    with pytest.raises(SystemExit) as error:
        hermes_main.cmd_update(t.args)
    assert error.value.code == 1
    out = capsys.readouterr().out
    assert 'Local edits (22):' in out
    assert '… and 7 more' in out
    lines = out.splitlines()
    shown = [ln for ln in lines[lines.index('  Local edits (22):') + 1:]
             if ln.startswith('    ') and not ln.strip().startswith('…')]
    assert len(shown) == update_cmd_stash._REFUSE_PATH_LIMIT  # order-proof: only the limit is listed
    assert git(t.clone, 'stash', 'list') == '' and git(t.clone, 'rev-parse', 'HEAD') == before
