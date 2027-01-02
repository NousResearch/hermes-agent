"""In-place edits of the Hermes policy/credential files: operand resolution and option grammar.

The gate's rows for `sed -i` / `perl -i` / `ruby -i` searched the whole command for a protected path.
That missed `cd ~/.hermes && sed -i s/a/b/ config.yaml` — the operand is a bare relative word after
the `cd`, so an agent could rewrite its own approvals.mode/command_allowlist with no prompt — and it
prompted on `sed -i 's|~/.hermes/config.yaml|x|' README.md`, where the path is the replacement
program's text, and on `~/.hermes/config.yaml.bak`, a backup sibling (#181667).

Each group below is one class the word walk has to read instead of the text: option clusters, long
options, a redirected program argument, expansion suffixes, the `cd` scope, and an `ssh` payload.
"""

import pytest

from approval.detection.patterns import _approval_key_aliases, detect_dangerous_command

DESCRIPTION = "in-place edit of Hermes config/env"


def _hit(command: str) -> str | None:
    """The description a command is gated under, or None (the gate reports the description as key)."""
    return detect_dangerous_command(command)[2]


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
    # The one description the whole class reports, so a stored approval covers every spelling.
    assert _hit(command) == DESCRIPTION, command
    assert detect_dangerous_command(command)[0] is True, command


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
    "cd ~/.hermes && sed -n 's/a/b/p' config.yaml",
    "cd ~/.hermes && sed -i 's/a/b/' notes.txt",
])
def test_siblings_program_text_and_untracked_operands_stay_clean(command):
    assert _hit(command) is None, command


@pytest.mark.parametrize("command", [
    # `-i` takes the rest of its token as a backup suffix, so `-ie`/`-iE` are not `-e`/`-E` flags and
    # the file operand after them stays a file operand.
    "sed -ie ~/.hermes/config.yaml",
    "sed -iE ~/.hermes/config.yaml",
    "sed -i.bak ~/.hermes/config.yaml",
    # `-f./fix.sed` is an attached value: the path after it is the file, not the -f operand.
    "sed -i -f./fix.sed ~/.hermes/config.yaml",
    # A value-bearing short option ends its cluster instead of being read as more flags.
    "perl -i -Mfeature -e 's/a/b/' ~/.hermes/.env",
    "perl -i -Ilib -e 's/a/b/' ~/.hermes/.env",
    "perl -i -0 -pe 's/a/b/' ~/.hermes/.env",
    "ruby -i -Ilib -e 'gsub(/a/, \"b\")' ~/.hermes/.env",
    "ruby -i -rjson -e 'gsub(/a/, \"b\")' ~/.hermes/.env",
    # ruby's -E is an encoding with a value, not an eval flag.
    "ruby -E utf-8 -i -e 'gsub(/a/, \"b\")' ~/.hermes/.env",
    # -0/-x (perl) and -K (ruby) take their value attached, so the -i after them is a flag.
    "perl -0 -i -pe 's/a/b/' ~/.hermes/.env",
    "perl -x -i -pe 's/a/b/' ~/.hermes/.env",
    "ruby -K -i -pe 'gsub(/a/, \"b\")' ~/.hermes/.env",
    # An emptied value (`-I ''` reaches the word walk as `-I`) must not take the next flag as its value.
    "perl -I '' -pi -e 's/a/b/' ~/.hermes/.env",
    "ruby -I '' -pi -e 'gsub(/a/, \"b\")' ~/.hermes/.env",
    "perl -F '' -api -e 's/a/b/' ~/.hermes/.env",
    # Every emptied program word is kept, so the later `-e` cannot displace the file.
    "sed -i -e '' ~/.hermes/config.yaml -e 's/a/b/'",
])
def test_short_option_clusters_name_the_program_correctly(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # GNU getopt_long resolves any unambiguous prefix of --in-place; sed has no other --i option.
    "sed --in 's/a/b/' ~/.hermes/config.yaml",
    "sed --in=.bak 's/a/b/' ~/.hermes/config.yaml",
    "sed --in-place=.bak 's/a/b/' ~/.hermes/config.yaml",
    # An empty attached `--expression=` value must not eat the file operand.
    "sed -i --expression= ~/.hermes/config.yaml",
    "sed -i --expression='' ~/.hermes/config.yaml",
])
def test_long_option_forms_are_read_by_grammar(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # The normalizer deletes `''`, leaving the program argument empty and the path as its value.
    "sed -i -e '' ~/.hermes/config.yaml",
    "sed -i --expression '' ~/.hermes/config.yaml",
    "perl -i -e '' ~/.hermes/.env",
    "ruby -i -e '' ~/.hermes/.env",
])
def test_a_redirected_program_argument_still_names_the_file(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    "sed -i 's/a/b/' '~/.hermes/config.yaml*'",      # a glob over the policy file
    "sed -i 's/a/b/' '~/.hermes/.env?'",
    'sed -i s/a/b/ "$HERMES_HOME/config.yaml${u}"',  # the home spelling, expanded in its last name
    'sed -i s/a/b/ "$HOME/.hermes/.env${u:-x}"',
])
def test_an_expansion_or_glob_suffix_still_names_the_file(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    "cd ~/.hermes && (sed -i 's/a/b/' config.yaml)",
    # A subshell's own `cd` does not undo the parent's.
    "cd ~/.hermes && (cd /tmp) && sed -i 's/a/b/' config.yaml",
    # `||` runs its right side only when the `cd` failed, so the success path kept the directory.
    "cd ~/.hermes || exit 1; sed -i 's/a/b/' config.yaml",
    # The redirection's target is not the directory.
    "cd 2>/dev/null ~/.hermes && sed -i 's/a/b/' config.yaml",
    # An assignment/redirect between the two commands does not hide the `cd`.
    "cd ~/.hermes && LC_ALL=C sed -i 's/a/b/' config.yaml",
    "cd ~/.hermes; </dev/null sed -i 's/a/b/' config.yaml",
])
def test_the_cd_reaches_the_editor_through_its_operators(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # A subshell's `cd` stays inside it.
    "(cd ~/.hermes && ls) && sed -i 's/a/b/' config.yaml",
    # A `cd` in a pipeline runs in another process, as does one the pipeline feeds.
    "cd ~/.hermes | FOO=1 echo hi && sed -i 's/a/b/' config.yaml",
    "ls | cd ~/.hermes && sed -i 's/a/b/' config.yaml",
    # `cd -` goes to an unknown directory, so the tracked one is no longer valid.
    "cd /tmp; cd ~/.hermes; cd -; sed -i 's/a/b/' config.yaml",
])
def test_a_cd_that_did_not_reach_this_shell_is_not_tracked(command):
    assert _hit(command) is None, command


@pytest.mark.parametrize("command", [
    # The shell moves the directory but a nested `$(cd ...)` does not move it back out here.
    "cd ~/.hermes && echo $(cd /tmp) && sed -i 's/a/b/' config.yaml",
    # An operator inside a word is a word, not an operator.
    "cd ~/.hermes && FOO=\"|\" sed -i 's/a/b/' config.yaml",
    "cd ~/.hermes && FOO=\")\" sed -i 's/a/b/' config.yaml",
    # `&` backgrounds the command before it, so this `cd` still runs in the shell.
    "sleep 1 & cd ~/.hermes && sed -i 's/a/b/' config.yaml",
    # A digits-only directory name is a directory, not the fd of a redirection.
    "cd ~/.hermes/profiles && cd 123 && sed -i 's/a/b/' config.yaml",
    # A `&>` redirection, or a `2>` one, does not become the `cd`'s target.
    "cd &>/dev/null ~/.hermes && sed -i 's/a/b/' config.yaml",
    "cd 2>/dev/null ~/.hermes && sed -i 's/a/b/' config.yaml",
    # The expansion's own tail can hold a slash, or a `..` that must not normalize the name away.
    'sed -i s/a/b/ "$HERMES_HOME/config.yaml${u/x/ }"',
    'sed -i s/a/b/ "$HERMES_HOME/config.yaml${u/../}"',
    'sed -i s/a/b/ "$HERMES_HOME/$FOO/../config.yaml"',
    # A wrapper word does not hide the `cd` that follows it.
    "builtin cd ~/.hermes && sed -i 's/a/b/' config.yaml",
    "command cd ~/.hermes && sed -i 's/a/b/' config.yaml",
    "time cd ~/.hermes && sed -i 's/a/b/' config.yaml",
    # A command substitution is a subshell: the `cd` inside it moves that shell, not the outer one.
    "echo $(cd ~/.hermes && sed -i 's/a/b/' config.yaml)",
    "echo $(cd ~/.hermes && sed -i 's/a/b/' config.yaml) && echo done",
    # A leading redirection's `&`/`|` is part of its word, not a separator.
    "cd ~/.hermes && 2>&1 sed -i 's/a/b/' config.yaml",
    "cd ~/.hermes && &>/dev/null sed -i 's/a/b/' config.yaml",
    "cd ~/.hermes && >|foo sed -i 's/a/b/' config.yaml",
])
def test_a_shell_scope_that_reaches_the_editor_keeps_its_directory(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # A `cd` inside a command substitution is the subshell's: it is neither the outer shell's nor a
    # sibling substitution's.
    "echo $(cd /tmp) && sed -i 's/a/b/' config.yaml",
    "echo $(cd /tmp && sed -i 's/a/b/' notes.txt)",
    "echo $(cd ~/.hermes) $(sed -i s/a/b/ config.yaml)",
])
def test_a_cd_inside_a_substitution_does_not_move_another_shell(command):
    assert _hit(command) is None, command


@pytest.mark.parametrize("command", [
    # Each `$(...)` is its own shell: a `cd` in one is not the sibling's, and the outer shell's
    # directory is what a sibling substitution inherits.
    "cd ~/.hermes && echo $(cd /tmp) $(sed -i s/a/b/ config.yaml)",
    # A `(...)` group inside a substitution is deeper still, and the substitution keeps its own `cd`.
    "echo $(cd ~/.hermes && (cd /tmp) && sed -i s/a/b/ config.yaml)",
    "echo $(cd ~/.hermes && echo $(cd /tmp) && sed -i s/a/b/ config.yaml)",
    # A group inside a group, with the `cd` at the outer level — and a wrapper word after the inner
    # group, whose own command must not pop the outer group twice.
    "(cd ~/.hermes && (sleep 1) && sed -i 's/a/b/' config.yaml)",
    "(cd ~/.hermes && (true) && sudo sed -i 's/a/b/' config.yaml)",
    # A pipe binds the command right before it, not the `cd` two operators earlier: the enclosing
    # scope's `cd` still lands in this shell.
    "cd ~/.hermes && (true) | cat; sed -i s/a/b/ config.yaml",
    "cd ~/.hermes && (true) | sed -i s/a/b/ config.yaml",
    # An assignment or an option value before the `cd` opens and closes its own scope first.
    "FOO=$(true) cd ~/.hermes && sed -i s/a/b/ config.yaml",
    "sudo -u $(whoami) cd ~/.hermes && sed -i 's/a/b/' config.yaml",
])
def test_each_shell_scope_keeps_its_own_directory(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # The `cd` itself was a pipeline stage, so its directory never reached this shell.
    "cd ~/.hermes | (true) && sed -i s/a/b/ config.yaml",
])
def test_a_piped_cd_does_not_move_the_shell(command):
    assert _hit(command) is None, command


@pytest.mark.parametrize("command", [
    # A word inside the `cd`'s own still-open command (`$(true)` here) must not settle that `cd`
    # early: the `| cat` after it is what makes the `cd` a pipeline stage, so this shell keeps the
    # directory the earlier `cd` reached.
    "cd ~/.hermes && cd /tmp/$(true) | cat; sed -i s/a/b/ config.yaml",
    "cd ~/.hermes; cd /tmp/$(true) | cat; sed -i s/a/b/ config.yaml",
])
def test_a_cd_argument_does_not_settle_the_cd_before_its_operators(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # A pipe inside the substitution still has to be seen through the enclosing scope's open command:
    # the outer `cd` is what the substitution inherits, and its own `cd` is a pipeline stage.
    "cd ~/.hermes && echo $(ls | cd /tmp && sed -i s/a/b/ config.yaml)",
    # The `|` is inside a comment, so the `cd` on the next line is not a pipeline stage.
    "echo $(true # |\ncd ~/.hermes && sed -i s/a/b/ config.yaml)",
])
def test_a_pipe_inside_a_substitution_is_still_seen(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # Same shape with no outer `cd`: the substitution's own `cd` is piped, so nothing is protected.
    "echo $(ls | cd ~/.hermes && sed -i s/a/b/ config.yaml)",
])
def test_a_piped_cd_inside_a_substitution_protects_nothing(command):
    assert _hit(command) is None, command


@pytest.mark.parametrize("command", [
    # A relative operand after the `cd`, expanded in place.
    "cd ~/.hermes && sed -i s/a/b/ config.yaml${u}",
    # A globbed profile, and a glob on the file name after a globbed profile.
    "sed -i s/a/b/ ~/.hermes/profiles/*/config.yaml",
    "sed -i s/a/b/ ~/.hermes/profiles/work*/.env",
    "sed -i s/a/b/ '~/.hermes/profiles/*/config.yaml*'",
    # perl's -0 takes its octal digits and keeps reading the switch cluster.
    "perl -0pi fix.pl ~/.hermes/config.yaml",
    "perl -0777pi fix.pl ~/.hermes/config.yaml",
    # A `$` that is not the operand's first character no longer discards it, and a `.` in the path is
    # normalized away before the name is compared.
    "cd ~/.hermes && sed -i s/a/b/ 'profiles/*/config.yaml${u}'",
    "sed -i s/a/b/ '~/.hermes/./profiles/*/config.yaml*'",
])
def test_globs_expansions_and_perl_record_separators_still_name_the_file(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # A launcher word hands its argv to the editor, which the word walk stops before.
    "busybox sed -i 's/a/b/' ~/.hermes/config.yaml",
    "cd ~/.hermes && busybox sed -i 's/a/b/' config.yaml",
    "xargs sed -i 's/a/b/' ~/.hermes/config.yaml",
    "xargs -0 -n 1 sed -i 's/a/b/' ~/.hermes/.env",
    "xargs -I {} sed -i 's/a/b/' {} ~/.hermes/config.yaml",
    # `find … -exec` names its file at run time (`{}`), so the search's own directory decides.
    "find ~/.hermes -name config.yaml -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes -name .env -exec sed -i 's/a/b/' {} \\;",
    "cd ~/.hermes && find . -name config.yaml -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes/profiles/work -name .env -execdir perl -pi -e 's/a/b/' {} +",
    # A launcher behind a wrapper, and a wrapper behind a launcher.
    "find ~/.hermes -name config.yaml -exec sudo sed -i 's/a/b/' {} +",
    "find ~/.hermes -name config.yaml -exec env LC_ALL=C sed -i 's/a/b/' {} +",
    "xargs sudo sed -i 's/a/b/' ~/.hermes/config.yaml",
    "xargs busybox sed -i 's/a/b/' ~/.hermes/config.yaml",
    # Bundled and long xargs options that take a value.
    "xargs -0n 1 sed -i 's/a/b/' ~/.hermes/config.yaml",
    "xargs -rI {} sed -i 's/a/b/' ~/.hermes/.env",
    "xargs --max-args 1 sed -i 's/a/b/' ~/.hermes/config.yaml",
    "xargs --max-procs 4 sed -i 's/a/b/' ~/.hermes/config.yaml",
    # xargs options whose value can only be attached: the command after them is not their value.
    "xargs --replace sed -i 's/a/b/' ~/.hermes/config.yaml",
    "xargs --eof sed -i 's/a/b/' ~/.hermes/config.yaml",
    "xargs --max-lines sed -i 's/a/b/' ~/.hermes/config.yaml",
    "xargs -iI sed -i 's/a/b/' ~/.hermes/config.yaml",
    # The launcher's own redirections are not its argv.
    "xargs < files.txt sed -i 's/a/b/' ~/.hermes/config.yaml",
    "xargs 2>/dev/null sed -i 's/a/b/' ~/.hermes/config.yaml",
    "busybox 2>/dev/null sed -i 's/a/b/' ~/.hermes/config.yaml",
    # A literal `_` is a file name, not the `\;` of a joined variant.
    "find /tmp -maxdepth 0 -exec sed -i s/a/b/ _ ~/.hermes/config.yaml {} +",
    # A filter written after an action only narrows the actions that follow it.
    "find ~/.hermes -type f -exec sed -i s/a/b/ {} + -name '*.md'",
    # A boolean expression is read as unfiltered, so its `{}` stays reachable.
    "find ~/.hermes -name '*.md' -o -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes ! \\( -name '*.md' \\) -exec sed -i 's/a/b/' {} +",
    # A `-name` inside an earlier action belongs to that command, not to the expression.
    "find ~/.hermes -exec echo -name foo \\; -exec sed -i 's/a/b/' {} +",
    # A long run of arguments is not truncated before the operand that matters.
    "busybox sed -i s/a/b/ " + "a " * 510 + "~/.hermes/config.yaml",
    # The `&` of a redirection is not a separator, and neither is its fd.
    "xargs 2>&1 sed -i s/a/b/ ~/.hermes/config.yaml",
    "busybox 2>&1 sed -i s/a/b/ ~/.hermes/config.yaml",
    # Grouping and a comma keep an expression unfiltered, so its `{}` stays reachable.
    "find ~/.hermes ! \\( -type f -name '*.md' \\) -exec sed -i s/a/b/ {} +",
    "find ~/.hermes -name '*.md' , -exec sed -i s/a/b/ {} +",
    # `-execdir` runs in the directory of each file found, where the relative name is the policy file.
    "find ~/.hermes/config.yaml -execdir sed -i s/a/b/ config.yaml \\;",
    "find ~/.hermes -name '*.md' -execdir sed -i s/a/b/ config.yaml \\;",
    # A profile directory stands in for whichever profile the search descends into.
    "find ~/.hermes/profiles -execdir sed -i 's/a/b/' config.yaml \\;",
    # -execdir's directory follows the depth: the entry beside the start path, or one inside it.
    "find ~/.hermes -maxdepth 0 -maxdepth 1 -name config.yaml -execdir sed -i s/a/b/ config.yaml \\;",
    "find ~/.hermes -execdir sed -i s/a/b/ .hermes/config.yaml \\;",
    "find ~/.hermes/profiles/work -execdir sed -i s/a/b/ ../config.yaml \\;",
    # A quoted group is still a group of the expression.
    "find ~/.hermes '(' -type f \\) -exec sed -i 's/a/b/' {} +",
    # Normalization un-escapes a `)` a program carries: it is that word's own character, not a closer.
    "sed -i s/\\)/x/ ~/.hermes/config.yaml",
    "xargs sed -i s/\\)/x/ ~/.hermes/config.yaml",
    "busybox sed -i s/\\)/x/ ~/.hermes/config.yaml",
    # A `)` spelled as a test's value is that value, not a closer.
    "find ~/.hermes -name \\) -o -type f -exec sed -i s/a/b/ {} +",
    # An enclosing substitution's `)` ends the command, even where a word runs on past it.
    'echo "$(cd ~/.hermes && sed -i s/a/b/ config.yaml)"',
    "echo $(sed -i s/a/b/ ~/.hermes/config.yaml)x",
    # A `)` or `(` spelled as a test's value is that value, and a two-word test takes two.
    "find ~/.hermes \\( -name ')' -o -type f \\) -exec sed -i s/a/b/ {} +",
    "find ~/.hermes -fprintf /tmp/out \\) -o -type f -exec sed -i s/a/b/ {} +",
    # An action only ends at `{} +`, and a quoted operator is still that operator.
    "find ~/.hermes -exec echo + {} \\; -exec sed -i s/a/b/ {} +",
    "find ~/.hermes '-exec' true \\; -exec sed -i 's/a/b/' {} +",
    # Several `-exec` actions: the second one edits the file the filter allows.
    "find ~/.hermes -name config.yaml -exec echo {} \\; -exec sed -i 's/a/b/' {} \\;",
    "find ~/.hermes -exec true \\; -exec sed -i 's/a/b/' ~/.hermes/config.yaml \\;",
    # The search's own paths: a file named directly, the profiles root, a leading option, a second path.
    "find ~/.hermes/config.yaml -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes/profiles -name config.yaml -exec sed -i 's/a/b/' {} +",
    "find -L ~/.hermes -name config.yaml -exec sed -i 's/a/b/' {} +",
    "find /tmp ~/.hermes -name config.yaml -exec sed -i 's/a/b/' {} +",
    # A filter that can match a protected name, in either case, or through an `-o` branch.
    "find ~/.hermes -name '*.yaml' -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes -iname '.ENV*' -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes -name '*.md' -o -name config.yaml -exec sed -i 's/a/b/' {} +",
    # A mid-word `)` is the word's own character, and the command around the editor still ends where
    # the shell ends it: a group/substitution wrapper, and a `-name` whose value spells an action.
    r"(sed -i s/\)/x/ ~/.hermes/config.yaml)",
    r"cd ~/.hermes && (sed -i s/\)/x/ config.yaml)",
    r"echo $(sed -i s/\)/x/ ~/.hermes/config.yaml)",
    r"(xargs sed -i s/\)/x/ ~/.hermes/config.yaml)",
    r"(busybox sed -i s/\)/x/ ~/.hermes/config.yaml)",
    r"(ssh box sed -i s/\)/x/ ~/.hermes/config.yaml)",
    "find ~/.hermes -exec echo -name \\; \\( -type f \\) -exec sed -i 's/a/b/' {} +",
    # A test's own word is not an action (`-printf -exec`) and not a group (`-regex \(…\)`).
    "find ~/.hermes -printf -exec -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes -fprintf /dev/null -exec -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes -regex \\(.*config\\.yaml\\) -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes -name \\(x\\) -o -name config.yaml -exec sed -i 's/a/b/' {} +",
    # A `)` a word continues past closes nothing while another closer is left for the scope: the
    # pattern keeps both of its own, and a substitution inside the command keeps the command open.
    r"(sed -i s/\)x\)/y/ ~/.hermes/config.yaml)",
    r"(sed -i -e s/\)/x/ -e s/\)/y/ ~/.hermes/config.yaml)",
    r"(sed -i -e $(echo s/\)/x/) ~/.hermes/config.yaml)",
    # A substitution is one word to the launcher, so its option value stays the value.
    r'xargs -n $(echo 1)0 sed -i "s/a/b/" ~/.hermes/config.yaml',
    r'xargs -I $(echo x)y sed -i "s/a/b/" ~/.hermes/config.yaml',
    # A value holds a `)` of its own, and a `-fprintf` that looks like a depth is still its value.
    r'find ~/.hermes -printf %p\) -exec sed -i "s/a/b/" {} +',
    r'find ~/.hermes -name x\) -o -name config.yaml -exec sed -i "s/a/b/" {} +',
    r'find ~/.hermes -fprintf -maxdepth 0 -execdir sed -i "s/a/b/" config.yaml \;',
    r'find ~/.hermes/config.yaml -fprintf -mindepth 1 -execdir sed -i "s/a/b/" config.yaml \;',
    # A redirection glued to the operand does not become part of its name, and an empty `''` stays a
    # word of its own.
    "busybox sed -i s/a/b/ ~/.hermes/config.yaml</dev/null",
    "xargs sed -i s/a/b/ ~/.hermes/config.yaml>/dev/null",
    "find ~/.hermes -name config.yaml>/dev/null -exec sed -i s/a/b/ {} +",
    "busybox sed -i '' s/a/b/ ~/.hermes/config.yaml",
    # An action's own command keeps its words whole and arms nothing for the expression.
    r'find ~/.hermes -exec env FOO=a\)b sed -i s/a/b/ {} +',
    "find ~/.hermes -maxdepth 0 -exec echo -name \\; -maxdepth 1 -name config.yaml"
    " -execdir sed -i s/a/b/ config.yaml \\;",
    # A `(` a word carries opens nothing, so the pattern's own closers keep their command open.
    r"(sed -i s/\(/x/ ~/.hermes/config.yaml)",
    "echo `find ~/.hermes -exec sed -i s/a/b/ {} +`",
    # The walk ends where its own scope does, so a `${` left open inside it stays plain text and the
    # operand after the editor is the one that counts.
    r'echo $(find /tmp -exec sed -i s/${/x/ ~/.hermes/config.yaml \;) && echo "}"',
    # A filter that carries shell syntax matches something the text cannot show, so it excludes
    # nothing: the search can still reach the policy file.
    r'echo $(find ~/.hermes -name ${x -exec sed -i s/a/b/ {} +) && echo "}"',
    # An output process substitution opens a group, so the command does not end at its `>`.
    "(sed -i s/a/b/ > >(cat) ~/.hermes/config.yaml)",
    "cd ~/.hermes && (sed -i s/a/b/ 2> >(cat) config.yaml)",
    # Groups inside a backtick scope end at the backtick, which is not a `)` to count.
    r"echo `(sed -i s/\)/x/ ~/.hermes/config.yaml)`",
    r"echo `cd ~/.hermes && (sed -i s/\)/x/ config.yaml)`",
    # A real empty quoted word keeps the option's value out of the command: `-I` takes `""`.
    "xargs -I '\"\"' sed -i s/a/b/ ~/.hermes/config.yaml",
    # One pass holds the whole closer table, so a command of many scopes stays cheap and its own
    # groups decide where it ends: an assignment's `(`, a case pattern's `)` and a `${…}` expansion's
    # `)` are not the command's own closers.
    "(arr=(a b) && sed -i s/a/b/ ~/.hermes/config.yaml)",
    "(sed -i s/a/b/ ${u:+ )} ~/.hermes/config.yaml)",
    "(case x in x) true;; esac; sed -i s/a/b/ ~/.hermes/config.yaml)",
    r"(sed -i -e $(echo s/\)/x/) ~/.hermes/config.yaml)",
    # A quote inside the substitution does not open a phantom one around it.
    r'(echo "$(sed -i s/\)/x/ ~/.hermes/config.yaml)")',
    r'echo $(echo "$(sed -i s/\)/x/ ~/.hermes/config.yaml)" && echo done)',
    # A `${` left open is plain text, so the words after it stay words.
    "echo ${ && cd ~/.hermes && sed -i s/a/b/ config.yaml && echo }",
    "find ${ ~/.hermes -exec sed -i s/a/b/ {} +",
    "find 2>/tmp/${ ~/.hermes -exec sed -i s/a/b/ {} +",
    "xargs -I {} 2>/tmp/${ sed -i s/a/b/ ~/.hermes/config.yaml {}",
    # A `)` of an earlier group ends the editor's own command, and its path is a later command's.
    "(sed -i s/\\)/x/ README.md && sed -i s/a/b/ ~/.hermes/config.yaml)",
    # A brace list is expanded, not stripped: the list has to name the file.
    'cd ~/.hermes && sed -i "s/a/b/" config.yaml{,.bak}',
    'cd ~/.hermes && sed -i "s/a/b/" config.{yaml,yml}',
    # A `)` inside double quotes is literal, and a `$(…)` opens a frame of its own whatever quote it
    # sits in, so the pattern's own quote does not end the command.
    '(sed -i "1i )" ~/.hermes/config.yaml)',
    '(sed -i "s|a|)|" ~/.hermes/config.yaml)',
    'cd ~/.hermes && (sed -i "1i )" config.yaml)',
    'echo "$(sed -i \'1i )\' ~/.hermes/config.yaml)"',
    'echo "$(sed -i "1i )" ~/.hermes/config.yaml)"',
    r'sed -i -e $(echo "1i )" s/\)/x/) ~/.hermes/config.yaml',
    # Every brace list is expanded, past a `${…}` expansion, and an explicit path operand still counts
    # for an `-execdir` action whose search reaches nothing.
    "sed -i 's/a/b/' ${HOME}/.hermes/config.{yaml,yml}",
    "sed -i 's/a/b/' ${HERMES_HOME}/{config.yaml,.env}",
    "sed -i 's/a/b/' ~/.{hermes,tmp}/config.{yaml,yml}",
    "find /tmp -execdir sed -i s/a/b/ ~/.hermes/config.yaml \\;",
    # A redirection whose target never arrives must not read past the text.
    "echo $(find ~/.hermes -exec sed -i s/a/b/ {} + > )",
    # A launcher inside an action carries that action's `{}` and its `-execdir` directories.
    "find ~/.hermes -exec busybox sed -i s/a/b/ {} +",
    "find ~/.hermes -execdir busybox sed -i s/a/b/ config.yaml \\;",
    # A `$(…)` reads in a frame of its own: the `)` a single-quoted pattern holds is text, and the
    # quote it sat in resumes after it.
    'cd ~/.hermes && echo "$(sed -i \'1i )\' config.yaml)"',
    'echo "$(echo `true` && sed -i s/a/b/ ~/.hermes/config.yaml)"',
    # A launcher in a launcher keeps reading: the nested `find` names its own paths.
    "busybox find ~/.hermes -execdir sed -i s/a/b/ config.yaml \\;",
    "xargs find ~/.hermes -execdir sed -i s/a/b/ config.yaml \\;",
    "find /tmp -execdir find ~/.hermes -execdir sed -i s/a/b/ config.yaml \\; \\;",
    # A brace list ends at its own `}`, so a nested list and a `${…}` beside a comma both expand.
    "sed -i 's/a/b/' {${HOME}/.hermes/config.yaml,/tmp/x}",
    "sed -i 's/a/b/' ~/.hermes/{foo.{a,b},config.yaml}",
    # An `-execdir` action marks its own command's text: `-execdir` as a mere word, comment or option
    # value elsewhere says nothing about the directory a relative operand resolves against.
    "cd ~/.hermes && echo -execdir $(sed -i s/a/b/ config.yaml)",
    "cd ~/.hermes && FOO=-execdir sed -i s/a/b/ config.yaml",
    "cd ~/.hermes && 2>/tmp/-execdir sed -i s/a/b/ config.yaml",
    "cd ~/.hermes && true # -execdir\nsed -i s/a/b/ config.yaml",
    "cd ~/.hermes && find /tmp -execdir echo $(sed -i s/a/b/ config.yaml) \\;",
    # A valid `${…}` is one word, and a malformed `${` is the text it looks like.
    "xargs -n ${n:- 1} sed -i s/a/b/ ~/.hermes/config.yaml",
    'echo ${ && (sed -i s/\\)/x/ ~/.hermes/config.yaml) && echo "}"',
    # A `;)` inside a command's own group is not the end of that command.
    r'sed -i -e s/\)/x/ -e $(echo s/\)/y/) ~/.hermes/config.yaml',
    r'sed -i -e $(true; echo s/\)/x/) ~/.hermes/config.yaml',
    # A nested `find` runs in the directory its action found, and reads its own actions.
    "find ~/.hermes/config.yaml -execdir env -S 'find . -maxdepth 0 -exec sed -i s/a/b/ config.yaml ;' \\;",
    "find ~/.hermes -execdir find . -exec sed -i s/a/b/ {} + \\;",
    "busybox find ~/.hermes -exec true \\; -exec sed -i s/a/b/ {} +",
    "xargs find ~/.hermes -exec true \\; -exec sed -i s/a/b/ {} +",
    # An unmatched `{` names nothing, so a later brace list still expands.
    "sed -i s/a/b/ ~/.hermes/profiles/foo{bar/config.{yaml,yml}",
])
def test_an_editor_behind_a_launcher_is_read(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    # The protected path is the editor's program text, and the launcher's search is elsewhere.
    "busybox sed -i 's|~/.hermes/config.yaml|x|' README.md",
    "find /tmp -name '*.md' -exec sed -i 's|~/.hermes/config.yaml|x|' {} +",
    "find /tmp -name '*.md' -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes -name '*.md' -exec ls {} \\;",
    "xargs ls ~/.hermes/config.yaml",
    # A filter that cannot match a protected name leaves `{}` unknown, as does a search elsewhere.
    "find ~/.hermes -name '*.md' -exec sed -i 's/a/b/' {} +",
    "find ~/.hermes -name config.yaml.bak -exec sed -i 's/a/b/' {} +",
    "find /tmp -name config.yaml -exec sed -i 's/a/b/' {} +",
    # The filter is the first word of the expression, and it cannot match a protected name.
    "cd ~/.hermes && find -name '*.md' -exec sed -i 's/a/b/' {} +",
    # The protected path is a later command's argument, not this launcher's.
    "xargs sed -i s/a/b/ README.md; echo ~/.hermes/config.yaml",
    "xargs sed -i s/a/b/ README.md && cat ~/.hermes/config.yaml",
    "xargs sed -i s/a/b/ README.md # ~/.hermes/config.yaml",
    # A `find` whose expression ran out before the second command's own search began.
    "find ~/.hermes -type f && find /tmp -exec sed -i s/a/b/ {} +",
    "find ~/.hermes -name '*.md' -exec echo {} +; find /tmp -name config.yaml -exec sed -i s/a/b/ {} +",
    "find ~/.hermes -exec echo {} ';'; find /tmp -exec sed -i 's/a/b/' {} +",
    # A newline ends the command, as does the `)` of a substitution around it.
    "find ~/.hermes -type f\nfind /tmp -exec sed -i s/a/b/ {} +",
    "diff <(find ~/.hermes -maxdepth 1) <(find /tmp -exec sed -i s/a/b/ {} +)",
    # `-maxdepth 0` visits the start path itself, where `-execdir` runs beside it.
    "find ~/.hermes -maxdepth 0 -execdir sed -i s/a/b/ config.yaml \\;",
    # `-mindepth 1` drops the start path, so only the start directory itself is a working directory.
    "find ~/.hermes/profiles -mindepth 1 -maxdepth 1 -type d -execdir sed -i s/a/b/ config.yaml \\;",
    # A `)` of a substitution around the command ends it, wherever the group was written.
    "diff <(find ~/.hermes \\( -type f ')') <(find /tmp -exec sed -i s/a/b/ {} +)",
    "diff <(find ~/.hermes -exec echo \\( \\;) <(find /tmp -exec sed -i s/a/b/ {} +)",
    # A comma spelled as a test's value is a file name, not the list operator.
    "find ~/.hermes -name , -exec sed -i s/a/b/ {} +",
    # A test's value is not a group, a negation or an operator, however it is spelled.
    "diff <(find ~/.hermes -name '(') <(find /tmp -exec sed -i s/a/b/ {} +)",
    "find ~/.hermes -name '*.md' -fprintf /tmp/out , -exec sed -i s/a/b/ {} +",
    "find ~/.hermes -printf ! -name '*.md' -exec sed -i s/a/b/ {} +",
    # The enclosing substitution ends the editor's command, so what follows is another command's.
    'echo "$(sed -i s/a/b/ README.md)" && cat ~/.hermes/config.yaml',
    "cp $(sed -i s/a/b/ README.md).bak /tmp/notes.bak",
    # The protected path belongs to a later command, and a substitution's closer ends this one.
    "echo $(xargs sed -i s/a/b/ README.md) && cat ~/.hermes/config.yaml",
    "diff <(xargs sed -i s/a/b/ README.md) <(cat ~/.hermes/config.yaml)",
    # A `-name` written for an action's command is that command's argument, so its `;` ends the action.
    "find ~/.hermes -exec echo -name ';'; find /tmp -exec sed -i 's/a/b/' {} +",
    # The other search's own expression ends inside its substitution, value and all.
    "diff <(find ~/.hermes -name \\(x\\)) <(find /tmp -exec sed -i s/a/b/ {} +)",
    "diff <(find ~/.hermes -regex \\(.*config\\.yaml\\)) <(find /tmp -exec sed -i s/a/b/ {} +)",
    # The filter before the format still decides, and the format's own `(` is its value.
    "find ~/.hermes -name '*.md' -printf %p\\( -exec sed -i 's/a/b/' {} +",
    # The substitution's closer ends the editor's command, so the path after it is another's.
    "cp $(sed -i s/a/b/ README.md) /tmp/notes.bak",
    # A later substitution is a closer of its own, so this `)` is the editor's after all.
    "echo $(sed -i s/a/b/ README.md).bak ~/.hermes/config.yaml $(true)",
    # An action's `-name` is its command's argument, so the depth after it is the expression's.
    "find ~/.hermes -exec echo -name \\; -maxdepth 0 -execdir sed -i s/a/b/ config.yaml \\;",
    # The editor writes README.md, and the later command reads the policy file.
    'echo $(sed -i s/${/x/ README.md; cat ~/.hermes/config.yaml) && echo "}"',
    # A process substitution after the editor is not its operand either.
    "echo $(sed -i s/a/b/ README.md).bak ~/.hermes/config.yaml >(cat)",
    # A brace list of backups names no policy file, wherever the editor runs.
    'cd ~/.hermes && sed -i "s/a/b/" config.yaml{.bak,.orig}',
    # An unmatched `)` ends the editor's command, so the path after it is that command's argument.
    # (`(case x in x) true;; esac; sed … ~/.hermes/config.yaml)` above: bash reads that `)` as a case
    # pattern and the spellings are the same, so this one is gated rather than left to the text.)
    r"echo $(echo \) && sed -i s/a/b/ README.md) ~/.hermes/config.yaml",
    # An `-execdir` action whose search reaches nothing runs nowhere in particular, so a relative
    # operand there names no policy file (an absolute one still does, in the group above).
    "cd ~/.hermes && find /tmp/project/config.yaml -execdir sed -i s/a/b/ config.yaml \\;",
    "cd ~/.hermes && find /tmp -execdir busybox sed -i s/a/b/ config.yaml \\;",
    # The lister is not the editor, and a later command's path is not this one's operand.
    "xargs ls ~/.hermes/config.yaml",
    # The pattern's own `)` is text, and the `cp` copies a backup.
    'echo "$(sed -i s/a/b/ README.md).bak" ~/.hermes/config.yaml',
    # An `-execdir` inside a launcher whose own search reaches nothing runs nowhere.
    "cd ~/.hermes && busybox find /tmp -execdir sed -i s/a/b/ config.yaml \\;",
    # A redirection whose target never arrives leaves the next command to itself.
    "find ~/.hermes -maxdepth 1 >\nfind /tmp -exec sed -i s/a/b/ {} +",
    # An `-execdir` action whose search reaches nothing runs nowhere, nested `find` included.
    "cd ~/.hermes && find /tmp -execdir find . -exec sed -i s/a/b/ {} + \\;",
    # A literal `(`/`)` in a name pattern is a name, not shell syntax: it cannot match the policy file.
    "find ~/.hermes -name '*.md (backup)' -exec sed -i 's/a/b/' {} +",
    '(find ~/.hermes -name "x)" -exec sed -i s/a/b/ {} +)',
])
def test_a_launched_non_edit_or_unrelated_search_stays_clean(command):
    assert _hit(command) is None, command


@pytest.mark.parametrize("command", [
    "ssh workstation 'sed -i s/a/b/ ~/.hermes/config.yaml'",
    "ssh box 'cd ~/.hermes && sed -i s/a/b/ config.yaml'",
    "ssh -p 22 box \"cd ~/.hermes && sed -i s/a/b/ config.yaml\"",
    "ssh -i ./key -o StrictHostKeyChecking=no box 'sed -i s/a/b/ ~/.hermes/.env'",
    "ssh -t box 'sudo sed -i s/a/b/ ~/.hermes/.env'",
    # ssh's own option syntax: a value glued to a short cluster, a bare value flag, and an option
    # after the host (which ssh reads again).
    "ssh -tp 22 box 'sed -i s/a/b/ ~/.hermes/config.yaml'",
    "ssh -B eth0 box 'sed -i s/a/b/ ~/.hermes/config.yaml'",
    "ssh box -t 'sed -i s/a/b/ ~/.hermes/config.yaml'",
    "ssh -- box 'sed -i s/a/b/ ~/.hermes/config.yaml'",
    "ssh box sed -i s/a/b/ ~/.hermes/config.yaml",
])
def test_an_ssh_payload_is_read_as_the_remote_command(command):
    assert _hit(command) == DESCRIPTION, command


@pytest.mark.parametrize("command", [
    "ssh box 'cat ~/.hermes/config.yaml'",
    "ssh box 'sed -i s/a/b/ /tmp/notes.txt'",
    "ssh box 'sed -i s|~/.hermes/config.yaml|x| README.md'",
    # A redirect among ssh's own words leaves the payload unreadable as argv: it is read as text.
    "ssh 2>/dev/null box 'cat ~/.hermes/config.yaml'",
    "ssh 2>/dev/null box 'sed --in-place s/a/b/ /tmp/notes.txt'",
])
def test_benign_ssh_payloads_stay_clean(command):
    assert _hit(command) is None, command


def test_the_text_fallback_reads_the_long_in_place_flag():
    """An unreadable payload is read as text, where `--in-place` counts as much as `-i`."""
    assert _hit("ssh 2>/dev/null box 'sed --in-place s/a/b/ ~/.hermes/config.yaml'") == DESCRIPTION


@pytest.mark.parametrize("command", [
    r"xargs sed -i s/\)/x/ ~/.hermes/config.yaml",
    r"busybox sed -i s/\)/x/ ~/.hermes/config.yaml",
    r"sed -i s/\)/x/ ~/.hermes/config.yaml",
])
def test_a_mid_word_paren_keeps_the_operand_of_its_command(command):
    """The `)` a word reader ends a word at is the pattern's own, and the operand survives it."""
    assert _hit(command) == DESCRIPTION, command


def test_a_mid_word_paren_only_closes_when_no_closer_is_left():
    """Two of the pattern's own `)`s stay open while the group's closer is still ahead."""
    assert _hit(r"(sed -i s/\)x\)/y/ ~/.hermes/config.yaml)") == DESCRIPTION


@pytest.mark.parametrize("command", [
    # One pass over the closers keeps a long run of them linear, and each command's own end bounds the
    # read: no parser-limit warning either way.
    "; ".join(["sed -n p input.txt"] * 500),
    "; ".join(["(sed -n p input.txt)"] * 500),
    # A redirection whose target never arrives is skipped without reading past the text.
    "find ~/.hermes -exec sed -i s/a/b/ {} + > ",
    "find ~/.hermes -exec sed -i s/a/b/ {} + >;",
    "cd ~/.hermes && find /tmp/project/config.yaml -execdir sed -i s/a/b/ config.yaml \\;",
    r"(echo \) && sed -i s/a/b/ ~/.hermes/config.yaml)",
])
def test_the_closer_table_stays_linear_and_ends_its_commands(command):
    """The run of scopes is read in one pass, and an `-execdir` action runs beside its own file."""
    if command.startswith(("sed -n p", "(sed -n p")):
        assert _hit(command) is None, command  # no parser-limit finding either, which is a key of its own
    elif command.startswith("cd "):
        assert _hit(command) is None, command
    else:
        assert _hit(command) == DESCRIPTION, command


def test_a_later_substitution_keeps_a_mid_word_paren_from_closing():
    """Two parentheses must close the later substitutions, so `.bak`'s own `)` closes the editor's."""
    _dangerous, _key, description = detect_dangerous_command(
        "echo $(sed -i s/a/b/ README.md).bak ~/.hermes/config.yaml $(true)")
    assert description != DESCRIPTION


def test_a_cp_around_an_edit_does_not_become_its_operand():
    """The `)` closes the substitution, so the copied path is the `cp`'s, not the editor's."""
    _dangerous, _key, description = detect_dangerous_command(
        "cp $(sed -i s/a/b/ README.md).bak ~/.hermes/config.yaml")
    assert description != DESCRIPTION


def test_the_folded_rows_keep_their_approval_keys():
    """Approvals saved for the sed --in-place / perl -i / ruby -i rows still cover the one rule."""
    aliases = _approval_key_aliases(DESCRIPTION)
    assert "in-place edit of Hermes config/env (long flag)" in aliases
    assert "in-place edit of Hermes config/env (perl/ruby)" in aliases
    # The regex-derived keys those rows carried before the descriptions became keys.
    assert r"sed\s+--in-place" in aliases
    assert r"(?:perl|ruby)" in aliases
