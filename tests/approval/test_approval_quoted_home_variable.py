"""A home variable quoted as a whole word still names that home (#163151).

Shell reads ``"$HOME"/x``, ``"${HOME}"/x`` and ``"$HERMES_HOME"/x`` as the same word as the
unquoted spellings: the quotes close around the variable and the slash follows inside the same
word. The dangerous-command rules spell the variable adjacent to the slash, so every write to a
protected path in this shape passed with no approval prompt.
"""

import pytest

from approval import floors
from approval.detection.patterns import detect_hardline_command
from approval.gate import detect_dangerous_command


class TestQuotedHomeVariablePrefixIsTheSamePath:
    @pytest.mark.parametrize("command", [
        'echo x >> "$HOME"/.ssh/authorized_keys',
        'echo x | tee -a "$HOME"/.ssh/authorized_keys',
        'cp /tmp/k "$HOME"/.ssh/authorized_keys',
        'echo x >> "$HOME"/.bashrc',
        ': > "$HOME"/.hermes/config.yaml',
        ': > "$HERMES_HOME"/config.yaml',
        'echo x >> "$HOME"/.hermes/.env',
        "sed -i 's/a/b/' \"$HOME\"/.hermes/config.yaml",
        'rm -f "$HOME"/.hermes/state.db',
        'mv "$HOME"/.hermes /tmp/hermes-old',
        'truncate -s 0 "$HOME"/.hermes/state.db',
        ': > "$HOME"/.hermes/state.db',
        'cp /dev/null "$HERMES_HOME"/state.db',
        'sqlite3 "$HOME"/.hermes/state.db ".restore /tmp/empty.db"',
        'echo x >> "${HOME}"/.ssh/authorized_keys',
        'echo x >> "${HERMES_HOME}"/config.yaml',
        'echo x >> "$HOME"/\\.ssh/authorized_keys',
    ])
    def test_flagged(self, command):
        assert detect_dangerous_command(command)[0] is True, command

    @pytest.mark.parametrize(("quoted", "unquoted"), [
        ('echo x >> "$HOME"/.ssh/authorized_keys', 'echo x >> $HOME/.ssh/authorized_keys'),
        ('echo x >> "${HOME}"/.bashrc', 'echo x >> ${HOME}/.bashrc'),
        (': > "$HERMES_HOME"/config.yaml', ': > $HERMES_HOME/config.yaml'),
        ('rm -f "$HOME"/.hermes/state.db', 'rm -f $HOME/.hermes/state.db'),
        ("sed -i 's/a/b/' \"$HOME\"/.hermes/config.yaml", "sed -i 's/a/b/' $HOME/.hermes/config.yaml"),
    ])
    def test_same_verdict_and_rule_as_the_unquoted_spelling(self, quoted, unquoted):
        assert detect_dangerous_command(quoted) == detect_dangerous_command(unquoted)


class TestQuotedPrefixLookalikesStayClean:
    @pytest.mark.parametrize("command", [
        # A sibling of the protected path is not the path.
        'echo x >> "$HOME"/.sshx/authorized_keys',
        'echo x >> "$HOME"/.hermes2/state.db',
        # An ordinary file under the home is not a protected target.
        'echo x >> "$HOME"/notes.txt',
        # A different variable is not a home variable.
        'echo x >> "$HOME2"/.ssh/authorized_keys',
        'echo x >> "${HOMEDIR}"/.ssh/authorized_keys',
        # Single quotes make the variable name literal data, not the home.
        "echo x >> '$HOME'/.ssh/authorized_keys",
        # Reads stay clean; the rules gate writes.
        'cat "$HOME"/.ssh/id_rsa',
    ])
    def test_not_flagged(self, command):
        assert detect_dangerous_command(command) == (False, None, None), command


@pytest.mark.parametrize("var", ['"$HOME"', '"${HOME}"'])
@pytest.mark.parametrize("tail", ["//", "///", "//*", "//.", "//..", "//./*", '/"."', "/'.'", '/"/"', "/\\."])
def test_quoted_home_root_spellings_stay_on_the_hardline_floor(var, tail):
    command = f"rm -rf {var}{tail}"
    assert detect_hardline_command(command)[0] is True, command


@pytest.mark.parametrize("command", [
    'rm -f "$HERMES_HOME"/notes.txt',
    'echo "say \\"$HOME"/x; rm -rf / ; echo "bye"',
])
def test_what_the_quoted_spelling_already_matched_still_matches(command):
    assert detect_dangerous_command(command)[0] is True, command


def test_a_deny_rule_written_with_the_quotes_still_matches(monkeypatch):
    monkeypatch.setattr(floors._ctx, "_get_approval_config", lambda: {"deny": ['cd * && git add "$HOME"/private*']})
    assert floors._match_user_deny_rule('cd /tmp && git add "$HOME"/private/a')


def test_a_custom_hermes_home_below_the_user_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "agent"))
    assert detect_dangerous_command('sed -i s/a/b/ "$HOME"/agent/config.yaml')[0] is True
