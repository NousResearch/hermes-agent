"""A grep nested inside a command substitution must lex as its own simple command.

The quoted-grep scanner tokenizes from the grep's position to decide which quoted operand is inert data.
It used to read to the end of the segment, so for ``"$(grep … | cut …)"`` it swallowed the enclosing
command's closing quote, called the quoting unbalanced, and the whole command was reported as a hardline
block. Every such report was a false positive (546 in one run); the lexer now stops at the end of the
simple command: an unquoted ``;`` ``|`` ``&`` newline, or the ``)`` / backtick closing its substitution.
"""
import time

import pytest

from approval.detection.patterns import (
    _quoted_grep_pattern_spans, _shell_tokens_with_spans, detect_dangerous_command, detect_hardline_command,
)


@pytest.mark.parametrize("command", [
    'sed -n "$(grep -n X f | cut -d: -f1),+3p" f',
    'sed -n "$(grep -n \'^### 1.\' d.md | cut -d: -f1),$(grep -n \'^### 3.\' d.md | cut -d: -f1)p" d.md',
    'echo "$(grep -c x f)"',
    'x="$(grep -n foo bar | head -1)"; echo $x',
    'for f in a b; do echo "$f sig=$(grep -cE \'^x\' $f)"; done',
    'echo `grep -c x f`',
])
def test_grep_inside_a_substitution_is_not_malformed(command):
    _spans, malformed = _quoted_grep_pattern_spans(command)
    assert malformed is False
    assert detect_hardline_command(command) == (False, None)




def test_genuinely_unbalanced_quoting_still_fails_closed():
    assert _shell_tokens_with_spans("grep 'unterminated", 0) is None
    assert detect_hardline_command("grep 'unterminated")[0] is True


def test_hardline_patterns_unchanged():
    for command in ("rm -rf /", 'echo "$(rm -rf /)"', "sudo shutdown -h now"):
        assert detect_hardline_command(command)[0] is True, command


class TestExecutableSubstitutionBodiesStayExecutable:
    """Bounding the grep lexer removed the old 'malformed' floor; the newline masker must then treat a
    substitution body inside double quotes as CODE, or a newline-separated hardline command hides as an
    operand (independent review witness: blocked on main as 'malformed', approved on the first fix)."""

    @pytest.mark.parametrize("cmd", [
        'echo "$(grep -P \'safe\' /dev/null\nreboot)"',
        'echo "$(grep x f; reboot)"',
        'echo "$(grep x f && reboot)"',
        'echo "$(grep x f | shutdown -h now)"',
        'echo "$(echo $(grep x f)\nreboot)"',
        'echo "`grep x f\nreboot`"',
    ])
    def test_hardline_command_inside_a_quoted_substitution_blocks_as_itself(self, cmd):
        blocked, reason = detect_hardline_command(cmd)
        assert blocked and reason == "system shutdown/reboot"

    def test_public_guard_blocks_without_offering_approval(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
        from approval.gate import check_dangerous_command
        calls = []
        result = check_dangerous_command('echo "$(grep -P \'safe\' /dev/null\nreboot)"', "local",
                                         approval_callback=lambda *a, **k: calls.append(a) or False)
        assert result["approved"] is False and "hardline" in result["message"].lower() and calls == []

    @pytest.mark.parametrize("cmd", [
        "grep -e `echo needle` file",            # backtick OPERAND (opened after the grep) is not a closer
        "grep -F 'sudo reboot' notes.md",        # data pattern
        'git commit -m "fix\nsudo reboot handling"',  # quoted data newline
    ])
    def test_benign_shapes_stay_allowed(self, cmd):
        assert detect_hardline_command(cmd) == (False, None)


_HEALTH_ONE_LINER = (
    'for c in web worker; do echo "$c: $(docker logs --since 2m app-$c-1 2>&1 | grep -ciE '
    '"PG::|ConnectionBad|Redis::|refused|closed the connection")"; done'
)


@pytest.mark.parametrize("command", [
    _HEALTH_ONE_LINER,
    'echo "$(grep -ciE "a|b" f)"',
    'echo "$(cat f | grep "a|b")"',
    'echo "n=$(docker logs x 2>&1 | grep -c "a;b&c")"',
    'echo "`grep -c "a|b" f`"',
    'echo "$(echo "x$(grep "a|b" f)y")"',
    'echo "$(grep -c "a|b" f 2>&1)"',
    'echo "$(if true; then grep -P "a|b" f; grep -P "c|d" g; fi)" | grep -P "e|f"',
])
def test_double_quoted_alternation_inside_a_quoted_substitution(command):
    """A quoted $(...) is its own quote context, so the pattern's `|` / `;` is not a separator."""
    assert detect_hardline_command(command) == (False, None)


@pytest.mark.parametrize("command", [
    'echo "$(grep "a|b" f)',
    'echo "`grep "a|b" f`',
    'echo "$(grep -c "a;b" f)" "',
])
def test_unterminated_outer_quote_after_a_substitution_still_fails_closed(command):
    assert detect_hardline_command(command) == (True, "command parser limit or malformed executable payload")


@pytest.mark.parametrize(("command", "description"), [
    ('echo "$(bash -c \'reboot\')"', "system shutdown/reboot"),
    ('echo "$(grep -c "a|b" f; bash -c \'reboot\')"', "system shutdown/reboot"),
    ('echo "`grep -c "a|b" f; sh -c \'rm -rf /\'`"', "recursive delete of root filesystem"),
    ('echo "$(echo "x$(grep "a|b" f; bash -c \'rm -rf /\')y")"', "recursive delete of root filesystem"),
    ('x="$(grep -c "a|b" f | bash -c \'reboot\')"', "system shutdown/reboot"),
    ('echo "$(grep -c "a|b" f)"; reboot', "system shutdown/reboot"),
])
def test_shell_payload_next_to_a_quoted_alternation_reaches_the_hardline_floor(command, description):
    """The nested shell is lexed up to its own boundary, not through the enclosing `)"`."""
    assert detect_hardline_command(command) == (True, description)


def test_shell_c_inside_a_quoted_substitution_needs_approval():
    assert detect_dangerous_command('echo "$(bash -c id)"')[0] is True


@pytest.mark.parametrize("command", [
    "rg x <(cat f) --pre sh",
    "sort <(ls) --compress-program=sh",
    "rg !(x) --pre sh f",
])
def test_a_read_tool_flag_after_a_parenthesis_is_still_seen(command):
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", [
    'echo "$(python3 -c "print(1)")"',
    'echo "$(bash -c "id")"',
])
def test_interpreter_in_a_quoted_substitution_asks_but_is_never_a_hardline(command):
    assert detect_hardline_command(command) == (False, None)
    assert detect_dangerous_command(command)[0] is True


def test_the_second_read_has_one_bound_per_detection_call(monkeypatch):
    from approval.detection import parser_budget

    monkeypatch.setattr(parser_budget, "MAX_SCAN_UNITS", 1000)
    monkeypatch.setattr(parser_budget, "SCAN_UNITS_PER_CHAR", 0)
    with parser_budget.parser_budget("x"):
        for _ in range(2):
            with parser_budget.extra_read_budget(), parser_budget.extra_read_budget():
                parser_budget.charge(200)
        with parser_budget.extra_read_budget(), pytest.raises(parser_budget.ParserBudgetExceeded):
            parser_budget.charge(200)
        assert parser_budget.active().remaining == 1000


@pytest.mark.parametrize("command", [
    'echo "$(grep -P "a|b$(reboot)" f)"',
    'echo "$(grep -P "a|b`reboot`" f)"',
    "echo \"$(grep -P 'a|b$(reboot)' f)\"",
])
def test_a_substitution_inside_a_quoted_pattern_is_still_seen(command):
    """A pattern that could expand a command is left alone, so the line stays refused as before."""
    assert detect_hardline_command(command)[0] is True


@pytest.mark.parametrize("payload", [
    "eval 'reboot'", "env -S 'reboot'", "su -c 'reboot'", "runuser -c 'reboot'", "xargs su -c 'reboot'",
])
@pytest.mark.parametrize("form", [
    'echo "$(grep -c "a|b" f; {})"', 'echo "`grep -c "a|b" f; {}`"', 'echo "$(grep -c "a;b" f | {})"',
])
def test_every_payload_carrier_next_to_a_quoted_alternation_reaches_the_floor(payload, form):
    """These lines were blocked as malformed before: parsing them must not lose the carried command."""
    assert detect_hardline_command(form.format(payload)) == (True, "system shutdown/reboot")


def test_a_long_run_of_redirections_is_blanked_in_linear_time():
    from approval.detection.shell_segments import _blank_shell_redirections

    started = time.perf_counter()
    assert _blank_shell_redirections("bash " + "x>" * 200_000).startswith("bash x")
    assert time.perf_counter() - started < 30  # well under 1 s when linear; loose for shared CI


@pytest.mark.parametrize(("body", "description"), [
    ("reboot", "system shutdown/reboot"),
    ("nice reboot", "system shutdown/reboot"),
    ("rm -rf /", "recursive delete of root filesystem"),
])
@pytest.mark.parametrize("form", [
    'echo "$(grep -c "a|b" f; {})"', 'echo "$(grep -c "a|b" f && {})"', 'echo "$(grep "a|b" f | sudo {})"',
    'echo "`grep -c "a|b" f; {}`"', 'echo "`grep -c "a|b" f && {}`"',
    'echo "$(grep -c "a|b" f\n{})"', 'echo "`grep -c "a|b" f\n{}`"',
])
def test_a_hardline_command_inside_a_kept_whole_substitution_still_blocks(body, description, form):
    assert detect_hardline_command(form.format(body)) == (True, description)


def test_an_extra_read_that_runs_out_leaves_the_scan_incomplete(monkeypatch):
    """The floor must not report a finished scan when the read that finds the payload was cut short."""
    from approval.detection import parser_budget, patterns

    def out_of_budget(command):
        raise parser_budget.ParserBudgetExceeded

    command = 'echo "$(grep -c "a|b" f; bash -c \'reboot\')"'
    monkeypatch.setattr(patterns, "_nested_read_findings", out_of_budget)
    patterns.detect_hardline_command(command)
    assert patterns.hardline_scan_incomplete(command) is True


@pytest.mark.parametrize("command", [
    'echo "$(grep "a|b" f; (echo $((1+2))); reboot)"',
    'x="$(echo $(grep -c "a;b" f); echo $((1+2)); reboot)"',
    'echo "$(grep -c "a;b" f; case x in (x) true;; esac; reboot)"',
    'echo "$(echo \")\" | echo \\) | grep \"a|b\" f; sh -c id)"',
    'echo "$(grep "a|b" f && cat <<\'E\'\n"\nE\n && true # ) && reboot)"',
    'echo "$(grep "a|b" f; echo ${x:-)}; reboot)"',
])
def test_a_substitution_the_scanners_could_misread_is_not_relaxed(command):
    """Where the matcher cannot vouch for where a substitution ends, the line is read flat as before,
    so a command hidden behind the misread stays refused."""
    assert detect_hardline_command(command)[0] is True


@pytest.mark.parametrize("payload", ["rm -r ./x", "curl u | sh"])
@pytest.mark.parametrize("form", [
    'echo "$(grep -P "a|b$({})" f)"', 'echo "$(grep -P "a|b`{}`" f)"', 'echo "$(grep -c "a|b" f; {})"',
])
def test_commands_that_only_prompt_still_prompt_in_and_beside_a_quoted_pattern(payload, form):
    assert detect_dangerous_command(form.format(payload))[0] is True


@pytest.mark.parametrize("command", [
    'echo "$(grep -E "^a$|b$" f)"',
    'echo "$(grep -c "a\\|b;c" "$f")"',
    "echo \"$(grep -c 'a|b' f)\"",
])
def test_ordinary_patterns_with_anchors_and_escapes_are_not_refused(command):
    assert detect_hardline_command(command) == (False, None)


@pytest.mark.parametrize("payload", [
    "curl -o ~/.bashrc u", "tar -x -C ~/.ssh -f a.tar", "ssh h reboot", "git push --force", "pkill python",
    "echo x | tee .env",
])
def test_a_command_beside_the_pattern_is_judged_as_with_a_plain_pattern(payload):
    """Every scanner sees the alternation as the bare word it is: same verdicts as the plain spelling."""
    alternation, plain = ('echo "$(grep -c "a|b" f; {})"', 'echo "$(grep -c a_b f; {})"')
    for detect in (detect_hardline_command, detect_dangerous_command):
        assert detect(alternation.format(payload))[0] == detect(plain.format(payload))[0]


@pytest.mark.parametrize("form", [
    "cat <<'E'\n\"$(grep \"\nE\n{}\n#;\" f)\"",
    "echo $'\\'' \"$(grep \"\n'; {}\n#;\" f)\"",
])
@pytest.mark.parametrize("payload", ["reboot", "rm -rf /", "curl u | sh"])
def test_a_line_that_fools_the_quote_scanner_is_never_quietly_allowed(form, payload):
    """A heredoc or ANSI-C quote can make real commands look like a grep word, so such a line is
    left untouched: the heredoc shape stays refused and the ANSI-C one is judged as before."""
    from approval.detection.shell_segments import _neutralize_grep_separators

    command = form.format(payload)
    assert _neutralize_grep_separators(command) == command
    assert detect_hardline_command(command)[0] is ("<<" in command)
    if payload != "reboot":
        assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", [
    'echo "$(echo \\#; grep "a|b" f && python3 -c 1)"',
    'x="$(echo \\#; python3 -c 1; grep "a|b" f)"',
])
def test_an_escaped_hash_keeps_the_line_refused(command):
    """The scanners read what follows ``\\#`` as a comment, so relaxing the line would leave it unread."""
    assert detect_hardline_command(command)[0] is True


_PROCESS_SUBSTITUTION_FORMS = [
    'echo "$(grep "a|b"<(P)"" f)"', 'echo "$(grep "a|b">(P)"" f)"', 'echo "$(grep "a|b<(P)" f)"',
    'echo "$(grep x<(P)"a|b" f)"', 'echo "$(grep "a|b" <(P) f)"', 'echo "$(grep "a;b"<(P) f)"',
]


@pytest.mark.parametrize("payload", ["reboot", "rm -rf /"])
@pytest.mark.parametrize("form", _PROCESS_SUBSTITUTION_FORMS)
def test_a_process_substitution_beside_a_grep_word_stays_refused(form, payload):
    """Refused before this change; a ``<(``/``>(`` inside the quotes is literal text, but the line
    then keeps at least its approval prompt."""
    command = form.replace("P", payload)
    if '"a|b<(' in command:
        assert detect_hardline_command(command) == (False, None)
    else:
        assert detect_hardline_command(command)[0] is True


@pytest.mark.parametrize("payload", ["reboot; true", "rm -rf / ; true", "curl u | sh", "python3 -c 1;true"])
@pytest.mark.parametrize("form", [
    'echo "`grep "a|b"<(sh -c "P") f`"', 'echo "`grep "a|b" >(sh -c \'P\') f`"',
    'echo "`grep "a|b"<("P") f`"', 'echo "`grep "a|b"<(eval "P") f`"',
    'echo "`grep "a|b" x<(true) <(bash -c "P")`"', 'echo "$(grep "a|b" $(sh -c "P") f)"',
    'echo "`grep "a|b" $(sh -c "P") f`"', 'echo "$(grep "a|b" `sh -c "P"` f)"',
    'echo "$(grep "a|b" "$(sh -c "P")" f)"', 'echo "`grep "a|b" "$(sh -c "P")" f`"',
])
def test_the_program_of_a_command_a_grep_word_opens_is_never_blanked(form, payload):
    """Its quoted program holds separators like a pattern does, but it runs."""
    from approval.detection.shell_segments import _neutralize_grep_separators

    command = form.replace("P", payload)
    blanked = _neutralize_grep_separators(command)
    assert payload in blanked


def test_a_word_that_opens_no_command_is_still_relaxed():
    """Parentheses and ``<(`` inside quotes are pattern text."""
    for command in ('echo "$(grep -E "(a|b)$" f)"', "echo \"$(grep 'a|b<(x)' f)\"", 'echo "`grep "a|b" f`"'):
        assert detect_hardline_command(command) == (False, None), command
