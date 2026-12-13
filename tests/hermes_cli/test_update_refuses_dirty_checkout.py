"""The dirty-checkout refusal (t_2a9952c2).

A NON-interactive update that finds local source edits must refuse before anything
moves — the old autostash ferried hot-patches onto the new build silently. The refuse
policy is the default; 'stash'/'discard' configs and --keep-stash opt back out.
"""
import pytest

from hermes_cli import main as hermes_main, update_cmd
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
