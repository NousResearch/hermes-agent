"""`hermes journey restore`: put back one earlier memory without touching the others.

Real files in a temp HERMES_HOME; the only earlier copies Hermes keeps are the memory store's
``<file>.bak.<ts>`` snapshots, so the tests seed one the way the store writes it."""

from __future__ import annotations

import argparse
import builtins

from agent.learning_graph import memory_fingerprint
from hermes_cli.journey import register_cli
from hermes_constants import get_hermes_home


def _run(argv):
    parser = argparse.ArgumentParser(prog="hermes journey")
    register_cli(parser)
    args = parser.parse_args(argv)
    return args.func(args)


def _node(text: str, index: int) -> str:
    return f"memory:profile:{index}:{memory_fingerprint(text)}"


def test_restore_reverts_one_wrong_summary_and_keeps_a_later_correction(capsys):
    mem = get_hermes_home() / "memories"
    mem.mkdir(parents=True, exist_ok=True)
    # Earlier state, kept as a store snapshot.
    (mem / "USER.md.bak.1700000000").write_text(
        "Works on the billing service, prefers short code reviews\n§\nLives in Lisbon", encoding="utf-8")
    # Now: a bad summary replaced the first fact, and the user later corrected the city by hand.
    wrong = "Works on billing and dislikes reviews"
    (mem / "USER.md").write_text(f"{wrong}\n§\nLives in Porto", encoding="utf-8")

    assert _run(["restore", _node(wrong, 0), "-y"]) == 0

    out = capsys.readouterr().out
    assert "-Works on billing and dislikes reviews" in out
    assert "+Works on the billing service, prefers short code reviews" in out
    assert (mem / "USER.md").read_text(encoding="utf-8").split("\n§\n") == [
        "Works on the billing service, prefers short code reviews", "Lives in Porto"]


def test_restore_says_there_is_no_history_before_offering_anything(capsys, monkeypatch):
    mem = get_hermes_home() / "memories"
    mem.mkdir(parents=True, exist_ok=True)
    (mem / "USER.md").write_text("Lives in Porto", encoding="utf-8")

    def _no_prompt(*_a, **_k):
        raise AssertionError("restore was offered without any history")

    monkeypatch.setattr(builtins, "input", _no_prompt)
    assert _run(["restore", _node("Lives in Porto", 0)]) == 1
    assert "No memory history is available" in capsys.readouterr().out
    assert (mem / "USER.md").read_text(encoding="utf-8") == "Lives in Porto"
