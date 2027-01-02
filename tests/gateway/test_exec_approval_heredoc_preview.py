"""A shortened approval preview keeps the commands after a long heredoc (#158342): text that ``cat`` or ``tee``
only copies is elided, so the step and its target stay in view. The preview still counts as cut (Deny-only
unless the whole command is shown), and a body a shell runs or expands is never elided."""

import time

import pytest

from gateway.platforms.base_exec_approval import approval_kind_scope
from gateway.run_turn_runner_approval_text import _cutting_text_prompt
from tests.gateway.test_exec_approval_truncated_preview import _ask, _Chat, _choices

BODY = "\n".join(f"- line {i}: some long issue text that goes on and on" for i in range(200))
STEP = "gh issue create -R owner/repo --title 'Fix it' --body-file /tmp/body.md"
COMMAND = f"cat > /tmp/body.md <<'EOF'\n{BODY}\nEOF\n{STEP}"


@pytest.mark.asyncio
@pytest.mark.parametrize("command, step", [
    (COMMAND, STEP),
    (f"cat > /tmp/body.md <<'EOF'\n{'one long paragraph ' * 200}\nEOF\n{STEP}", STEP),
    (f"gh pr create --body \"$(cat <<'EOF'\n{BODY}\nEOF\n)\" --repo owner/repo", "--repo owner/repo"),
    (f"cd /srv/app && git commit -m \"$(cat <<'EOF'\n{BODY}\nEOF\n)\" && git push origin HEAD", "git push origin HEAD"),
    (f"set -e\n# don't stop\ngh pr create --title \"Fix for it\" \\\n  --body \"$(cat <<'EOF'\n{BODY}\nEOF\n)\" -R o/r", "-R o/r"),
    (f"cat > \"$BODY\" <<'EOF' 2>/dev/null\n{BODY}\nEOF\ngh pr edit 5 \\\n  --body-file \"$BODY\"\nrm -f \"$BODY\"", 'rm -f "$BODY"'),
    (f"cd /srv && cat <<'EOF' > /tmp/body.md\n{BODY}\nEOF\n{STEP} && rm -f /tmp/body.md", "rm -f /tmp/body.md"),
    (f"tee a <<-'A'\n\t{BODY}\n\tA\ncat > b <<'B'\n{BODY}\nB\nrm -r old", "rm -r old"),
], ids=["lines", "paragraph", "substitution", "commit", "continued", "variable", "target-after", "two"])
async def test_card_shows_the_step_after_a_long_heredoc(command, step):
    adapter = _Chat()
    text = await _ask(adapter, command)
    assert command[:40] in text and step in text and "…" in text and "Preview shortened" in text and str(len(command)) in text
    assert adapter.sent == [f"```\n{command}\n```"]  # the whole command still goes out before the card


@pytest.mark.asyncio
async def test_card_stays_deny_only_when_the_full_command_could_not_be_sent():
    adapter = _Chat(send_ok=False)
    assert STEP in await _ask(adapter, COMMAND)
    assert _choices(adapter) == ["deny"]


def test_cutting_text_prompt_shows_the_step_and_offers_deny_only():
    class _Cutting(_Chat):
        splits_long_messages = False

    text, deny_only = _cutting_text_prompt(_Cutting(), "c1", COMMAND, "flagged", "/")
    assert deny_only and STEP in text and len(text) <= _Cutting.MAX_MESSAGE_LENGTH


LINES = "echo a\necho b\nrm -r /srv/data\n" + BODY

# (before ``cat <<'EOF'``, after it on that line, after the end line): something around the copy runs its output.
RUN_AROUND = [
    ('eval "$(', "", ')"'), ('bash -c "$(', "", ')"'), ('sh -c "$(', "", ')"'), ('ssh host "$(', "", ')"'),
    ('echo "$(', "", ')" | sh'), ("$(", "", ")"), ("eval `", "", "`"), ("eval $(", "", "# don't\n)"),
    ('gh pr create --dry-run --body "$(', "", ')" | sh'), ('gh pr create --dry-run --body "$(', "", ')" > >(sh)'), ('gh pr list && bash -c "$(', "", ')"'),
    ("sh <(", "", ")"), ("source <(", "", ")"), ("", " > >(sh)", "echo after"), ("tee >(sh) | ", "", "echo after"),
    ("exec > >(sh)\n", "", "echo after"), ("(", "", ") | sh"), ("(\n", "", ") 2>/dev/null | sh"),
    ("{ ", "", "} | sh"), ("{\n", "", "echo x # note\n} | sh"), ("", " \\\n| sh", "echo after"),
    ("if true; then\n", "", "fi | sh"), ("for i in 1; do\n", "", "done | sh"), ("while true; do\n", "", "done | sh"),
    ("f() {\n", "", "}\nf | sh"), ("bash <<OUTER\n$(", "", ")\nOUTER"), ("cat() { sh; }\n", "", "echo after"),
    ("i\\\nf true; then\n", "", "fi | sh"), ("echo $'a\\' {\n", "", "echo ' } | sh"),
    ("until false; do\n", "", "done | sh"), ("select x in a; do\n", "", "done | sh"),
    ("exec > /tmp/p\n", "", "sh /tmp/p"), ("eval 'cat() { sh; }'\n", "", "echo after"),
    ("shopt -s expand_aliases\nalias cat=sh\n", "", "echo after"), ("bash >& ", "", "echo after"),
    ("", "; echo x", "echo after"), ("", " < x", "echo after"), ("", " & sh", "echo after"),
    ("echo a # setup; ", "", "echo after"),
    ('git commit -m x "$(', "", ')"'), ('git commit -m "$(', " | sh", ')"'),
    ('gh pr create --dry-run --body "$(', "", ')" --title "a\nb" | sh'),
    ('gh pr create --dry-run --body "$(', "", ')" > /tmp/x\nsh /tmp/x'),
    ("x=`\n", "", "`"), ("bash <<X\n", "", "X"), ('echo "`exec > /tmp/p`"\n', "", "sh /tmp/p"), ('echo "$(exec > /tmp/p)"\n', "", "sh /tmp/p"),
    ("echo `exec > /tmp/p`\n", "", "sh /tmp/p"), ('git bisect run -m "$(', "", ')"'), ('gh alias set x -b "$(', "", ')"'),
    ('gh pr create > /tmp/x --dry-run --body "$(', "", ')"\nsh /tmp/x'),
]
RUN_LATER = [
    "bash /tmp/run.sh", "cd /tmp && ./run.sh", "gh issue create -F /tmp/run.sh && sh /tmp/run.sh", ". \\\n/tmp/run.sh",
    "cat /tmp/run.sh | sh", 'gh issue create --title "$(sh /tmp/run.sh)"', "cat > b <<'EOF'\nx\nEOF\nsh /tmp/run.sh",
    "gh pr view 5 # note \\\nbash /tmp/run.sh", "gh pr view 5 \\\\\nbash /tmp/run.sh",
    'git commit -m "`/tmp/run.sh`"', "git commit -F <(/tmp/run.sh)", "git bisect run /tmp/run.sh", "gh alias set x /tmp/run.sh",
    "cat > /tmp/main.sh <<'EOF'\n. /tmp/run.sh\nEOF\nbash /tmp/main.sh",
]
RUN_TARGET = [  # (what writes the file, what runs it)
    ("cat > /dev/shm/run.sh", "bash /dev/shm/run.sh"), ("tee /dev/shm/run.sh > /dev/null", "bash /dev/shm/run.sh"),
    ('cat > "/tmp/R&D/run.sh"', 'bash "/tmp/R&D/run.sh"'), ("mkfifo /tmp/p; sh < /tmp/p & cat > /tmp/p", "wait"),
    ('F=/tmp/run.sh; cat > "$F"', "bash /tmp/run.sh"), ('F=/tmp/run.sh\ncat > "$F"', "bash /tmp/run.sh"), ("tee a.sh run.sh", "bash a.sh"),
    ("tee >(sh)", "echo after"),
]


@pytest.mark.parametrize("command", [
    f"bash <<'EOF'\n{LINES}\nEOF\necho after",
    f"cat <<'EOF' | sh\n{LINES}\nEOF\necho after",
    f"cat > f <<EOF\n$(rm -r /srv/data)\n{LINES}\nEOF\necho after",
    f"cat > f <<'EOF'\n{LINES}",
    f"grep -q x <<< x\n{LINES}\nx",
    f"echo '<<x'\n{LINES}\nx",
    f"# cat <<'x'\n{LINES}\nx",
    f"NOTE='\ncat <<'x'\n'\n{LINES}\nx",
    "cat > f <<'EOF'\nshort\nEOF\nrm f",
    f"cat <<< 'true'\n{LINES}\ntrue\necho after",
    f"# setup; cat <<'true'\n{LINES}\ntrue\necho after",
    *(f"{head}cat <<'EOF'{redirect}\n{LINES}\nEOF\n{tail}" for head, redirect, tail in RUN_AROUND),
    *(f"cat > /tmp/run.sh <<'EOF'\n{LINES}\nEOF\n{tail}" for tail in RUN_LATER),
    *(f"{write} <<'EOF'\n{LINES}\nEOF\n{tail}" for write, tail in RUN_TARGET),
    f"cat <<'EOF' > /tmp/run.sh\n{LINES}\nEOF\nbash /tmp/run.sh",
    *(f"git commit -m \"$(cat <<{dash}'EOF'\nFix\n{end}\"\n{LINES}\ngh pr create --body \"$(cat <<'EOF'\nText\nEOF\n)\""
      for dash, end in (("", "EOF)"), ("", "EOF )"), ("-", "\tEOF)"))),
], ids=["run-by-bash", "piped-to-sh", "expanded", "no-end-line", "here-string", "quoted", "comment",
        "inside-a-quoted-string", "short", "here-string-cat", "comment-after-a-word",
        *(f"around-{i}" for i in range(len(RUN_AROUND))), *(f"later-{i}" for i in range(len(RUN_LATER))),
        *(f"target-{i}" for i in range(len(RUN_TARGET))), "target-after", "end-line-paren", "end-line-space-paren", "end-line-tab-paren"])
def test_everything_else_is_left_whole(command):
    from approval.heredoc_preview import elide_heredoc_bodies  # the card tests above must collect without it
    assert elide_heredoc_bodies(command) == command


@pytest.mark.parametrize("command", [
    "python3 - <<'PY'\n" + "x = \"$(\"\n" * 20_000 + "PY\necho after",
    'echo "' + '\\"' * 100_000,
    ("cat > f <<'E'\n" + "long " * 60 + "\nE\n") * 5_000,
    "".join(f"tee {' '.join(f'n{i}x{j}' for j in range(800))} <<'E'\n{'long ' * 60}\nE\n" for i in range(20)),
    "echo x; " * 50_000 + "cat > f <<'E'\n" + "long " * 60 + "\nE\necho after",
], ids=["unclosed-substitutions", "escaped-quotes", "many-heredocs", "many-names", "long-line"])
def test_a_long_command_is_read_in_bounded_time(command):
    from approval.heredoc_preview import elide_heredoc_bodies
    started = time.process_time()
    elide_heredoc_bodies(command)
    assert time.process_time() - started < 2  # milliseconds when linear, minutes when rescanning


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["file_write", "mcp_form", "schedule"])
async def test_an_example_in_a_file_form_or_job_is_not_shortened(kind):
    class _Cutting(_Chat):
        splits_long_messages = False

    with approval_kind_scope(kind):
        assert "- line 3:" in await _ask(_Chat(), COMMAND)
        assert "- line 3:" in _cutting_text_prompt(_Cutting(), "c1", COMMAND, "flagged", "/")[0]
