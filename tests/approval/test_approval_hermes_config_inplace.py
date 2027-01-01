"""In-place edits of the Hermes policy/credential files: `cd`-relative operands and program text.

The gate's rows for `sed -i` / `perl -i` / `ruby -i` searched the whole command for a protected path.
That missed `cd ~/.hermes && sed -i s/a/b/ config.yaml` — the operand is a bare relative word after
the `cd`, so an agent could rewrite its own approvals.mode/command_allowlist with no prompt — and it
prompted on `sed -i 's|~/.hermes/config.yaml|x|' README.md`, where the path is the replacement
program's text, and on `~/.hermes/config.yaml.bak`, a backup sibling (#181667).
"""

import pytest

from approval.detection.patterns import _approval_key_aliases, detect_dangerous_command

DESCRIPTION = "in-place edit of Hermes config/env"


@pytest.mark.parametrize("command", [
    "cd ~/.hermes && sed -i 's/a/b/' config.yaml",
    "cd $HOME/.hermes && sed -i 's/a/b/' config.yaml",
    "cd $HERMES_HOME && sed -i 's/a/b/' config.yaml",
    "cd ~/.hermes; perl -pi -e 's/a/b/' .env",
    "cd ~/.hermes && ruby -i -pe 'gsub(/a/, \"b\")' .env",
    "cd ~/.hermes/profiles/work && sed -i 's/a/b/' config.yaml",
    "cd ~/.hermes/profiles/work && perl -i -pe 's/a/b/' .env",
    "cd ~/.hermes/profiles/work; sed -i 's/a/b/' ../../config.yaml",
    "cd ~/.hermes && sed -i -e 's/a/b/' -- config.yaml",
    # No `cd`: the operand reaches the file through the home spellings, and through an expansion
    # suffix that still names it.
    "sed -i 's/a/b/' ~/.hermes/config.yaml",
    "sed --in-place 's/a/b/' ~/.hermes/config.yaml",
    "perl -pi -e 's/a/b/' ~/.hermes/.env",
    'sed -i s/a/b/ "~/.hermes/config.yaml${u:+\\ }"',
])
def test_in_place_edit_of_the_hermes_config_env_prompts(command):
    dangerous, key, description = detect_dangerous_command(command)
    assert dangerous is True, command
    # The one description the whole class reports, so a stored approval keeps covering every spelling.
    assert key == description == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # The protected path is the sed PROGRAM's text; the file being rewritten is README.md.
    "sed -i 's|~/.hermes/config.yaml|config.yml|' README.md",
    "sed -i 's|$HERMES_HOME/.env|env|' README.md",
    # Backup and example siblings are different files.
    "sed -i 's/a/b/' ~/.hermes/config.yaml.bak",
    "sed -i 's/a/b/' ~/.hermes/.env.example",
    "sed -i 's/a/b/' ~/.hermes/profiles/work/config.yaml.orig",
    # A bare relative operand with no tracked `cd` is not the Hermes home; neither is a `cd` elsewhere.
    "sed -i 's/a/b/' config.yaml",
    "cd /tmp && sed -i 's/a/b/' config.yaml",
    "cd ~/.hermes | sed -i 's/a/b/' config.yaml",
    "cd ~/.hermes && sed -n 's/a/b/p' config.yaml",
    "cd ~/.hermes && sed -i 's/a/b/' notes.txt",
])
def test_siblings_program_text_and_untracked_operands_stay_clean(command):
    dangerous, _key, _description = detect_dangerous_command(command)
    assert dangerous is False, command


def test_the_folded_sed_long_flag_and_perl_ruby_rows_keep_their_approval_keys():
    """Approvals saved for the sed --in-place / perl -i / ruby -i rows still cover the one rule."""
    aliases = _approval_key_aliases(DESCRIPTION)
    assert "in-place edit of Hermes config/env (long flag)" in aliases
    assert "in-place edit of Hermes config/env (perl/ruby)" in aliases
