"""A shortened approval preview keeps the commands after a long heredoc (#158342): text that ``cat`` or ``tee``
only copies is elided, so the step and its target stay in view. The preview still counts as cut (Deny-only
unless the whole command is shown), and a body a shell runs or expands is never elided."""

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
    (f"tee a <<-'A'\n\t{BODY}\n\tA\ncat > b <<'B'\n{BODY}\nB\nrm -r old", "rm -r old"),
], ids=["lines", "paragraph", "substitution", "two"])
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
], ids=["run-by-bash", "piped-to-sh", "expanded", "no-end-line", "here-string", "quoted", "comment",
        "inside-a-quoted-string", "short"])
def test_everything_else_is_left_whole(command):
    from approval.heredoc_preview import elide_heredoc_bodies  # the card tests above must collect without it
    assert elide_heredoc_bodies(command) == command


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["file_write", "mcp_form", "schedule"])
async def test_an_example_in_a_file_form_or_job_is_not_shortened(kind):
    class _Cutting(_Chat):
        splits_long_messages = False

    with approval_kind_scope(kind):
        assert "- line 3:" in await _ask(_Chat(), COMMAND)
        assert "- line 3:" in _cutting_text_prompt(_Cutting(), "c1", COMMAND, "flagged", "/")[0]
