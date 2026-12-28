"""An approximate match must not overwrite a line the edit never named, nor hide that it was refused."""

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.fuzzy import format_no_match_hint, fuzzy_find_and_replace
from tools.builtin.files.operations import ShellFileOperations


@pytest.fixture(params=["replace", "v4a"])
def send(request, tmp_path):
    """Send one edit to a file through the given patch mode; returns ``(success, error, bytes on disk)``."""
    target = tmp_path / "service.py"
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    def _send(old, new, content=None, hint=""):
        if content is not None:
            target.write_bytes(content.encode())
        if request.param == "replace":
            result = fops.patch_replace(str(target), old, new)
        else:
            lines = [f"-{line}" for line in old.split("\n")] + [f"+{line}" for line in new.split("\n")]
            result = fops.patch_v4a("\n".join(["*** Begin Patch", f"*** Update File: {target}", f"@@ {hint} @@" if hint else "@@",
                                               *lines, "*** End Patch"]))
        return result.success, result.error or "", target.read_bytes().decode()

    return _send


PAY = "def pay():\n    charge(card, amount)\n    return total"
PAID = PAY.replace("charge", "refund")


def test_refused_block_does_not_move_the_edit_to_another_function(send):
    content = ("def handler(request):\n    audit_log(request.user_id)\n    return process(request)\n\n"
               "def handlers(request):\n    validate(request.token)\n    return process(request)\n")
    success, error, after = send("def handler(request):\n    validate(request.token)\n    return process(request)",
                                 "def handler(request):\n    rate_limit(request)\n    return process(request)", content)
    assert (success, after) == (False, content) and "audit_log" in error


@pytest.mark.parametrize("content, old, new", [
    ("def f():\n    return response.text() + cached_value\n",
     "    return response.json() + cached_value", "    return response.text()"),
    (PAY + "\n", PAID, "    return total"),
])
def test_refused_edit_whose_new_text_covers_only_part_of_the_block_is_a_failure(send, content, old, new):
    success, _error, after = send(old, new, content)
    assert (success, after) == (False, content)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_sending_a_landed_edit_again_succeeds(send, newline):
    """Also with a context hint next to a similar block, where the V4A retry must not apply it again."""
    far = "\n# filler" * 400
    content = f"{PAY}\n{far}\n# hint\n{PAY.replace('pay', 'pays')}\n".replace("\n", newline)
    landed = content.replace("charge", "refund", 1)
    for _ in range(2):
        success, error, after = send(PAY, PAID, content, hint="# hint")
        assert (success, after) == (True, landed), error
        content = None


class TestContentDivergenceGuard:
    """A fuzzy match must not overwrite a region whose content differs from
    old_string in more than formatting, even when a first/last-line anchor or a
    partial line overlap lines up. Otherwise the edit lands on the wrong text
    and the tool still reports success."""

    def test_block_anchor_partial_middle_does_not_overwrite(self):
        # The file's middle line is a real audit_log call. old_string names a
        # different statement that never existed in the file, but shares the
        # first and last lines. This must not replace the audit_log line.
        content = (
            "def handler(request):\n"
            "    audit_log(request.user_id)\n"
            "    return process(request)\n"
        )
        old_string = (
            "def handler(request):\n"
            "    validate(request.token)\n"
            "    return process(request)"
        )
        new_string = (
            "def handler(request):\n"
            "    rate_limit(request)\n"
            "    return process(request)"
        )
        new, count, strategy, _err = fuzzy_find_and_replace(content, old_string, new_string)
        assert count == 0, f"overwrote a non-matching region via {strategy}"
        assert new == content
        assert "audit_log(request.user_id)" in new

    def test_context_aware_short_line_drift_does_not_overwrite(self):
        # context_aware accepts a line once it is 0.80 similar, so a one-line
        # old_string naming a different argument landed on the real call and
        # rewrote it. The guard needs the region itself to match.
        content = "def check(request):\n    validate(request.user)\n    return True\n"
        new, count, strategy, _err = fuzzy_find_and_replace(
            content, "validate(request.token)", "validate(request.session)")
        assert count == 0, f"overwrote a different call via {strategy}"
        assert new == content

    @pytest.mark.parametrize("ours, asked", [
        ("    audit.log(order, total)", '    print("debug", total)'),
        ("    charge(card, amount)", "    refund(card, amount)"),
        ("    audit.log(order, total)", ""),
        ("    add_notification_handler(callback)", "    del_notifications_handler(callback)"),
        ("    if not user.is_admin:", "    if user.is_admin:"),
        ("    if count >= limit:", "    if count <= limit:"),
        ("    total = price + discount", "    total = price - discount"),
    ])
    def test_one_unnamed_line_refuses_the_whole_block(self, ours, asked):
        """The other lines match exactly and outweigh it in any whole-block score."""
        block = "def pay(order):\n    total = order.total + order.tax\n{}\n    notify(order.customer, total)\n    return total"
        content = block.format(ours) + "\n"
        new, count, strategy, err = fuzzy_find_and_replace(content, block.format(asked), "pass")
        assert (new, count) == (content, 0), f"overwrote it via {strategy}"
        assert format_no_match_hint(err, count, block.format(asked), content)

    @pytest.mark.parametrize("ours, asked", [
        ("    recieve(message, timeout)", "    receive(message, timeout)"),
        ("    userName = fetch(userId)", "    user_name = fetch(user_id)"),
        ("  port: 8080", "  port: 8081"),
        ("    a = b + c", "    a=b+c"),
        ("    client.send(payload, retries, timeout)", "    client.send(payload, retries)"),
        ("- restart the gateway after the update", "* restart the gateway after the update"),
    ])
    def test_a_slip_in_a_named_line_still_lands(self, ours, asked):
        content = f"def pay(order):\n{ours}\n    return total\n"
        new, count, strategy, _err = fuzzy_find_and_replace(content, content.replace(ours, asked).rstrip("\n"), "pass")
        assert (new, count, strategy) == ("pass\n", 1, "block_anchor")
