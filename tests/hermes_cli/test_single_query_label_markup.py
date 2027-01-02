"""The non-quiet ``-q`` query label prints the prompt as text, not rich markup.

A prompt containing something that looks like a closing tag (``[/shop/](url)``,
common in pasted markdown links) made ``console.print`` raise ``MarkupError``
before the turn started.
"""

from __future__ import annotations

from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console

import cli


@pytest.mark.parametrize(
    "query",
    ["fix [/shop/](https://example.test) please", "keep [bold]this[/bold] literal"],
)
def test_query_label_prints_markup_like_prompt_literally(monkeypatch, query):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setattr(cli, "_should_seed_interactive", lambda *a, **k: False)
    monkeypatch.setattr(cli, "_collect_query_images", lambda q, i: (q, []))
    monkeypatch.setattr(cli, "_collect_kanban_task_images", lambda imgs: [])
    monkeypatch.setattr(cli, "_finalize_single_query", lambda c: None)
    buf = StringIO()
    stub = SimpleNamespace(
        _single_query_mode=False,
        _claim_active_session=lambda *a, **k: True,
        console=Console(file=buf, force_terminal=False, width=200),
        _show_security_advisories=lambda: None,
        chat=lambda *a, **k: "response",
        _print_exit_summary=lambda **k: None,
        _last_turn_result=None,
    )
    try:
        cli._run_single_query_mode(stub, query, None, False, True)
    except SystemExit:
        pass
    assert query in buf.getvalue()
