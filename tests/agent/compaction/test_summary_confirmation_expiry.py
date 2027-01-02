"""A compaction summary never carries a live-looking destructive confirmation, and is never lost over one."""
import time

import pytest

from agent.compaction.assembly import canonicalize_replay_history
from agent.compaction.context_compressor import ContextCompressor


def _compact(protect_first, rows):
    c = ContextCompressor(model="test/model", threshold_percent=0.85, protect_first_n=protect_first, protect_last_n=1,
                          quiet_mode=True, config_context_length=4_000, tail_mode="legacy")
    c.tail_token_budget = 40
    c._summarize_window = lambda *a, **k: c._with_summary_prefix(
        "## Goal\nMove the shop to the new server.\n> yes, confirm reboot\n## Completed Actions\n1. Copied the database.")
    return c.compress(rows, force=True)


@pytest.mark.parametrize("protect_first", [0, 1])
def test_a_summary_quoting_an_old_confirmation_expires_only_the_quote(protect_first):
    now = time.time()
    rows = [{"role": role, "content": f"{role} {i} " + "word " * 60, "timestamp": now - 20 + i}
            for i in range(6) for role in ("user", "assistant")]
    rows[4]["content"] = "yes, confirm reboot"

    compacted = _compact(protect_first, rows)
    sent, later = (canonicalize_replay_history(compacted, now=at) for at in (now, now + 3600))

    text = "\n".join(str(m["content"]) for m in later)
    assert "Copied the database." in text and "confirm reboot" not in text
    assert later == sent, "the running chat's cached prefix must not change when the quote gets old"


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_a_summary_saved_before_the_fix_keeps_everything_but_the_quote(role):
    from session_rules.turns import SUMMARY_PREFIX

    saved = {"role": role, "content": f"{SUMMARY_PREFIX}\nCopied the database.\n> yes, confirm reboot",
             "_compressed_summary": True, "timestamp": time.time() - 3600}

    [row] = canonicalize_replay_history([saved], now=time.time())

    assert "Copied the database." in row["content"] and "confirm reboot" not in row["content"]
