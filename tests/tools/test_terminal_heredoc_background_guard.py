"""Regression tests for conservative heredoc-aware background-'&' detection.

Context: ``_foreground_background_guidance`` blocks a foreground command that
looks like it backgrounds a process with ``&`` (so the agent is nudged toward
``terminal(background=true)``). Before scanning, it calls ``_strip_quotes`` to
blank out quoted content so an ``&`` *inside a string* isn't mistaken for the
shell background operator.

Bug (#63788): ``_strip_quotes`` documented that it strips "heredoc-style
inline text" but had no heredoc handling, so a foreground command carrying a
heredoc whose BODY contains a spaced ``&`` was wrongly rejected. Real-world
triggers:

- ``osascript <<'EOF' ... set x to "a" & b ... EOF``  (AppleScript concat)
- ``python3 <<'EOF' ... z = a & b ... EOF``            (Python bitwise-and)

The fix masks heredoc bodies via ``approval.detection.shell_heredoc`` — conservatively.
The guard may ignore ampersands only in quoted heredoc bodies sent to known
non-shell interpreters. Unknown, expandable (unquoted delimiter), nested,
backgrounded, or shell-consumed bodies stay visible so process-management
guidance cannot be bypassed: a false positive on exotic syntax is acceptable,
hiding a real background operator is not.
"""

import pytest

from approval.detection.shell_heredoc import strip_inert_heredoc_bodies
from tools.terminal_tool import (
    _foreground_background_guidance as guidance,
)

# Build commands without a literal '&' in this source where convenient, so the
# test file itself never trips a naive scanner. AMP is just an ampersand.
AMP = chr(38)
NL = chr(10)


class TestInertQuotedHeredocPayloadAllowed:
    """A spaced '&' inside a quoted, inert heredoc body is payload."""

    def test_applescript_string_concat(self):
        cmd = (
            "osascript <<'EOF'" + NL
            + 'set out to "count " ' + AMP + " (count of items)" + NL
            + "EOF"
        )
        assert guidance(cmd) is None

    def test_python_bitwise_and(self):
        cmd = "python3 <<'EOF'" + NL + "z = a " + AMP + " b" + NL + "print(z)" + NL + "EOF"
        assert guidance(cmd) is None


    def test_double_quoted_delimiter(self):
        cmd = 'cat <<"EOF"' + NL + "foo " + AMP + " bar" + NL + "EOF"
        assert guidance(cmd) is None

    def test_dash_delimiter_tab_indented_close(self):
        cmd = "cat <<-'EOF'" + NL + "\tfoo " + AMP + " bar" + NL + "\tEOF"
        assert guidance(cmd) is None

    def test_quoted_delimiter_with_punctuation(self):
        cmd = (
            "python3 - <<'END.X'" + NL
            + "mode = current " + AMP + " mask" + NL
            + "END.X"
        )
        assert guidance(cmd) is None

    def test_multiple_quoted_heredocs_on_one_opener(self):
        cmd = (
            "python3 - <<'A' 3<<'B'" + NL
            + "one " + AMP + " two" + NL
            + "A" + NL
            + "three " + AMP + " four" + NL
            + "B"
        )
        assert guidance(cmd) is None

    def test_env_prefix_and_interpreter_path(self):
        cmd = (
            "FOO=1 env /usr/bin/python3.12 - <<'PY'" + NL
            + "x = a " + AMP + " b" + NL
            + "PY"
        )
        assert guidance(cmd) is None

    @pytest.mark.parametrize(
        "prefix",
        [
            pytest.param("cd /tmp && ", id="and-list-prefix"),
            pytest.param("echo 'ready to run'; ", id="semicolon-prefix"),
            pytest.param("printf ignored | ", id="pipeline-prefix"),
        ],
    )
    def test_owner_after_shell_prefix(self, prefix):
        cmd = (
            prefix + "python3 - <<'PY'" + NL
            + "value = left " + AMP + " right" + NL
            + "PY"
        )
        assert guidance(cmd) is None

    @pytest.mark.parametrize("redirect", ["2>&1", "&>/tmp/python.log"])
    def test_owner_with_fd_redirect(self, redirect):
        cmd = (
            "python3 - <<'PY' " + redirect + NL
            + "value = left " + AMP + " right" + NL
            + "PY"
        )
        assert guidance(cmd) is None


class TestUnsafeHeredocPayloadRemainsVisible:
    """Bodies that can execute (or can't be proven inert) stay scanned.

    These are deliberate false positives: the model quotes the delimiter or
    splits the command, rather than the guard risking a bypass.
    """

    def test_unquoted_delimiter_is_still_scanned(self):
        # Unquoted bodies undergo shell expansion — $(...) inside would run.
        cmd = "cat <<EOF" + NL + "foo " + AMP + " bar" + NL + "EOF"
        assert guidance(cmd) is not None

    def test_unquoted_command_substitution_is_still_scanned(self):
        cmd = (
            "cat <<EOF" + NL
            + "$(nohup sleep 10 >/dev/null 2>" + AMP + "1 " + AMP + ")" + NL
            + "EOF"
        )
        assert guidance(cmd) is not None

    def test_shell_interpreter_payload_is_still_scanned(self):
        cmd = (
            "bash <<'EOF'" + NL
            + "nohup sleep 10 >/dev/null 2>" + AMP + "1 " + AMP + NL
            + "EOF"
        )
        assert guidance(cmd) is not None

    def test_python_elsewhere_does_not_authorize_bash_heredoc(self):
        cmd = (
            "python3 -c 'pass'; bash <<'EOF'" + NL
            + "nohup sleep 10 " + AMP + NL
            + "EOF"
        )
        assert guidance(cmd) is not None

    def test_pipeline_python_does_not_authorize_bash_heredoc(self):
        cmd = (
            "bash <<'EOF' | python3" + NL
            + "nohup sleep 10 " + AMP + NL
            + "EOF"
        )
        assert guidance(cmd) is not None

    def test_downstream_shell_keeps_body_visible(self):
        cmd = (
            "cat <<'EOF' | sh" + NL
            + "nohup sleep 10 " + AMP + NL
            + "EOF"
        )
        assert guidance(cmd) is not None

    def test_nested_substitution_does_not_authorize_heredoc(self):
        cmd = (
            "python3 -c $(bash <<'SH'" + NL
            + "nohup sleep 100 >/dev/null 2>" + AMP + "1 " + AMP + NL
            + "printf pass" + NL
            + "SH" + NL
            + ")"
        )
        assert guidance(cmd) is not None

    def test_allowlisted_name_function_keeps_body_visible(self):
        cmd = (
            "python3() { bash; }; python3 <<'PY'" + NL
            + "nohup sleep 10 " + AMP + NL
            + "PY"
        )
        assert guidance(cmd) is not None


class TestInactiveMarkersCannotHideShellTail:
    """Fake '<<' markers must not swallow a later real background operator."""

    def test_marker_in_comment_does_not_hide_background_command(self):
        cmd = ": # <<EOF" + NL + "nohup sleep 10 " + AMP
        assert guidance(cmd) is not None

    def test_marker_in_multiline_quote_does_not_hide_background_command(self):
        cmd = "printf '<<EOF" + NL + "literal'" + NL + "sleep 100 " + AMP
        assert guidance(cmd) is not None

    def test_here_string_does_not_hide_background_command(self):
        cmd = "cat <<<EOF" + NL + "nohup sleep 10 " + AMP
        assert guidance(cmd) is not None

    def test_unterminated_heredoc_keeps_everything_visible(self):
        cmd = "python3 - <<'PY'" + NL + "sleep 100 " + AMP
        assert guidance(cmd) is not None

    def test_line_continuation_keeps_opener_background_visible(self):
        cmd = (
            "python3 - <<'PY' \\" + NL
            + "  >/dev/null " + AMP + NL
            + "print('ok')" + NL
            + "PY"
        )
        assert guidance(cmd) is not None


class TestRealBackgroundingStillBlocked:
    """A genuine shell-level '&' must still be caught after the fix."""

    def test_trailing_background(self):
        assert guidance("python3 server.py " + AMP) is not None

    def test_inline_background(self):
        assert guidance("sleep 100 " + AMP + " echo done") is not None

    def test_background_on_heredoc_opener(self):
        cmd = "python3 - <<'PY' " + AMP + NL + "print('ok')" + NL + "PY"
        assert guidance(cmd) is not None

    def test_fd_redirect_does_not_hide_trailing_background(self):
        cmd = (
            "python3 - <<'PY' 2>"
            + AMP
            + "1 "
            + AMP
            + NL
            + "print('ok')"
            + NL
            + "PY"
        )
        assert guidance(cmd) is not None

    def test_background_after_heredoc(self):
        # A real backgrounding '&' AFTER the closing delimiter is still caught.
        cmd = (
            "python3 - <<'PY'" + NL
            + "print('ok')" + NL
            + "PY" + NL
            + "long_running " + AMP
        )
        assert guidance(cmd) is not None



class TestStripHelpers:
    """Direct unit checks on the masking helpers."""


    def test_masking_preserves_line_structure(self):
        cmd = (
            "python3 - <<'PY'" + NL
            + "a " + AMP + " b" + NL
            + "c " + AMP + " d" + NL
            + "PY" + NL
            + "echo done"
        )
        assert strip_inert_heredoc_bodies(cmd).count(NL) == cmd.count(NL)

    def test_multiple_sequential_heredocs(self):
        cmd = (
            "cat <<'A'" + NL + "one " + AMP + " two" + NL + "A" + NL
            + "cat <<'B'" + NL + "three " + AMP + " four" + NL + "B"
        )
        stripped = strip_inert_heredoc_bodies(cmd)
        assert (" " + AMP + " ") not in stripped

    def test_ambiguous_input_returned_unchanged(self):
        # Unparseable '<<' token → fail closed, identical string back.
        cmd = "cat <<" + NL + "text " + AMP + " more"
        assert strip_inert_heredoc_bodies(cmd) == cmd

    def test_delimiter_requires_exact_terminator_line(self):
        # Indented terminator doesn't close a normal heredoc; the heredoc is
        # unterminated → everything stays visible.
        cmd = (
            "python3 - <<'PY'" + NL
            + "payload " + AMP + " text" + NL
            + "\tPY"
        )
        assert strip_inert_heredoc_bodies(cmd) == cmd

    def test_dash_heredoc_space_indented_line_is_body(self):
        # For <<- only TABS are stripped before terminator comparison. A
        # space-indented " PY" line does NOT close the heredoc (verified
        # against real bash), so the following "sleep 7 &" line is still BODY
        # text — inert data that cat prints — and masking it is correct.
        cmd = (
            "cat <<-'PY'" + NL
            + "payload" + NL
            + " PY" + NL
            + "sleep 7 " + AMP + NL
            + "PY" + NL
            + "echo after"
        )
        stripped = strip_inert_heredoc_bodies(cmd)
        assert "sleep 7 " + AMP not in stripped
        assert "echo after" in stripped

    @pytest.mark.parametrize(
        ("opener", "delimiter"),
        [("python3 - <<'PY'", "PY"), ("osascript <<'EOF'", "EOF")],
    )
    def test_strict_view_keeps_code_consumer_bodies_visible(self, opener, delimiter):
        # #127698: a python/osascript body is executable payload, not data — a
        # security scanner must be able to see it (mask_code_consumers=False).
        cmd = opener + NL + "os.system('x')" + NL + delimiter
        assert strip_inert_heredoc_bodies(cmd, mask_code_consumers=False) == cmd

    def test_strict_view_still_masks_cat_body(self):
        cmd = "cat <<'EOF'" + NL + "payload text" + NL + "EOF"
        assert "payload" not in strip_inert_heredoc_bodies(cmd, mask_code_consumers=False)

    def test_default_view_still_masks_code_consumers(self):
        # The lenient default is unchanged: the #63788 guidance fix keeps treating a
        # python bitwise-and inside a quoted body as payload, not a background operator.
        cmd = "python3 - <<'PY'" + NL + "z = a " + AMP + " b" + NL + "PY"
        assert (" " + AMP + " ") not in strip_inert_heredoc_bodies(cmd)


class TestTextToolHeredocBodies:
    """#168448: a quoted heredoc fed to a tool that reads it as message or document
    text (``gh issue create --body-file -``, ``git commit -F -``, ``tee``,
    ``kubectl apply -f -``) carries prose, so a spaced '&' in it is not a background
    operator. Only the foreground guards read it that way: forms that hand the body
    to a shell stay visible, and the approval / cron lifecycle views are unchanged.
    """

    @pytest.mark.parametrize(
        "opener",
        [
            pytest.param(
                "gh issue create --repo o/r --title t --body-file - <<'EOF'",
                id="gh-issue-create",
            ),
            pytest.param("gh pr create --title t --body-file - <<'EOF'", id="gh-pr-create"),
            pytest.param("git commit -F - <<'EOF'", id="git-commit"),
            pytest.param("tee notes.md <<'EOF'", id="tee"),
            pytest.param("kubectl apply -f - <<'EOF'", id="kubectl-apply"),
        ],
    )
    def test_prose_ampersand_in_text_tool_body_is_not_backgrounding(self, opener):
        cmd = (
            opener + NL
            + "Root cause (lines 83-84 " + AMP + " 258-265), R " + AMP + " D notes" + NL
            + "EOF"
        )
        assert guidance(cmd) is None
        # The approval floors and the cron lifecycle guard read the default and
        # strict views: the body stays visible to both.
        assert strip_inert_heredoc_bodies(cmd) == cmd
        assert strip_inert_heredoc_bodies(cmd, mask_code_consumers=False) == cmd

    @pytest.mark.parametrize(
        "opener",
        [
            pytest.param("git -c alias.x='!sh' x <<'EOF'", id="git-alias-runs-shell"),
            pytest.param("gh codespace ssh <<'EOF'", id="gh-remote-shell"),
            pytest.param("kubectl exec -i pod -- sh <<'EOF'", id="kubectl-exec-shell"),
            pytest.param("git commit -F - <<'EOF' | sh", id="piped-into-shell"),
            pytest.param("git commit -F - <<EOF", id="unquoted-delimiter"),
            pytest.param("tee notes.md <<'EOF' " + AMP, id="ampersand-on-opener"),
            pytest.param(
                "git() { bash; }; git commit -F - <<'EOF'", id="function-shadows-git"
            ),
        ],
    )
    def test_shell_reaching_text_tool_forms_stay_blocked(self, opener):
        cmd = opener + NL + "sleep 30 " + AMP + NL + "EOF"
        assert guidance(cmd) is not None
