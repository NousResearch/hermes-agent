"""Mutating ``git config`` invocations require approval; proven read-only forms stay unprompted (#72576)."""

import pytest

from approval.gate import detect_dangerous_command


class TestDetectDangerousGitConfig:
    @pytest.mark.parametrize("command", [
        "git config user.name foo",
        "git config --global user.email bar@baz",
        "git config --local core.editor vim",
        "git config --system foo.bar value",
        "git config --worktree foo.bar value",
        "git config --edit",
        "git config -e",
        "git config --global --type=bool foo.bar true",
        "git config --type bool --global foo.bar true",
        "git config foo.bar true --global --type=bool",
        "git config --add foo.bar value",
        "git config --global --replace-all foo.bar value",
        "git config --unset user.name",
        "git config --unset-all foo.bar",
        "git config --remove-section foo",
        "git config --rename-section old new",
        "git config --file .gitconfig user.name x",
        "git config --file=.gitconfig user.name x",
        "git -C /repo config user.name x",
        "git --git-dir=.git config core.editor vim",
        "cd repo && git config --local user.name x",
        'git con"fig" --global user.name x',
        "echo $(git config --global user.name x)",
        "bash -c 'git config --global user.name x'",
        "git config set --global user.name x",
        "git config unset --global user.name",
        "git config --future-option user.name x",
        "git config --global",
        "git config -- foo.bar --value",
        # egilewski review (2026-08-14): option ordering must not matter — git's
        # parse-options permutes, so action and scope flags land in either order.
        "git config --global --add user.name foo",
        "git config --add --global user.name foo",
        "git config --unset --global user.name",
        "git config --local --rename-section old.name new.name",
        "git config --worktree --add core.editor vim",
        "git config --system --replace-all user.email a@b.c",
        "git config --remove-section --global user",
        "git config --file other.cfg --unset user.name",
        "git config --file=other.cfg --remove-section user",
        "git config --fixed-value --unset-all user.name exact",
        # Value operands that LOOK like options: git stops parsing options at the first
        # operand (STOP_AT_NON_OPTION), so a trailing option-looking token is a VALUE the
        # write stores (verified against git 2.53: `git config user.name --global` writes
        # name = --global), never a benign scope/action flag.
        "git config user.name --global",
        "git config user.name --type=bool",
        "git config user.name -e",
        "git config user.name --file=x",
        "git config user.name --add",
        "git config key value2 --add",
        "git config user.name --unset",
        # Empty-string value literals: shlex keeps '' as a distinct operand (an empty-value
        # write in git), but normalization deletes the literal — classification must see it.
        "git config user.name ''",
        'git config user.name ""',
        "git config user.name '' --global",
        "git config '' x",
    ])
    def test_mutating_and_ambiguous_forms_require_approval(self, command):
        dangerous, key, desc = detect_dangerous_command(command)
        assert dangerous is True, command
        assert key == "git config write (modifies identity or repository configuration)"
        assert desc == key

    @pytest.mark.parametrize("command", [
        "git config --list",
        "git config --global --list --show-origin",
        "git config --get user.name",
        "git config --global --type=bool --show-origin --get foo.bar",
        "git config --get-all foo.bar",
        "git config --get-regexp '^foo\\.'",
        "git config --get-urlmatch http.https://example.com https://example.com",
        "git config user.name",
        "git config --global --type=bool user.enabled",
        "git config --file .gitconfig user.name",
        "git config --file=.gitconfig --get user.name",
        "git config --blob=HEAD:.gitmodules --get submodule.foo.url",
        "git config list --no-global --no-show-origin",
        "git config get --url=https://example.com http.https://example.com",
        "git config get --value='^true$' --type=bool user.enabled",
        "git config get -tbool --default=false user.enabled",
        "git config list -f/dev/null",
        "git -C /repo --no-pager config --global --get user.name",
        "git config get --global user.name",
        "git config list --show-scope",
        'echo "git config user.name x"',
        "echo ok; git config --get user.name",
        # Reads stay safe when option-looking tokens follow an explicit read action or
        # subcommand: git dispatches the subcommand first and keeps parsing its options.
        "git config --get user.name --global",
        "git config --get user.name --fixed-value=y",
        "git config --get user.name ''",
        "git config --default --add --get user.name",
        "git config --default=--add --get user.name",
        "git config list --no-global",
        "git config --show-origin --name-only --get-regexp 'user\\..*'",
        "git config --global --show-origin --name-only --list",
        "git config --show-scope --show-origin --list -z",
    ])
    def test_read_only_forms_stay_unprompted(self, command):
        assert detect_dangerous_command(command) == (False, None, None), command
