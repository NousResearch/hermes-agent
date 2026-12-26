"""LaTeX math in an answer reaches the terminal as symbols; code and ``raw`` mode keep it as written."""

import io
import re

import pytest
from rich.console import Console

ANSWER = r"""If $x \leq y$ then \alpha \to \beta, see `\to` and C:\in\data.
    - nested $a \neq b$

| rule | $p \geq q$ |
|---|---|
| cost | $395k vs $483k |

```tex
| a \to b |
$x \leq y$
```
Last \infty"""
MATH = ("x ≤ y then α → β", r"C:\in\data", "nested a ≠ b", "p ≥ q", "$395k vs $483k", r"a \to b", r"$x \leq y$", "Last ∞")


def _plain(text: str) -> str:
    return re.sub(r" +", " ", re.sub(r"\x1b\[[0-9;]*m", "", text))


@pytest.mark.parametrize("mode", ["strip", "render", "raw"])
def test_streamed_answer_shows_math_as_symbols(monkeypatch, mode):
    import cli as climod

    cli = climod.HermesCLI.__new__(climod.HermesCLI)
    cli.show_reasoning = cli.show_timestamps = False
    cli.final_response_markdown = mode
    cli._reset_stream_state()
    emitted = []
    monkeypatch.setattr(climod, "_cprint", emitted.append)
    monkeypatch.setattr(climod, "_terminal_width_for_streaming", lambda: 100)
    for i in range(0, len(ANSWER), 7):  # chunks split macros and fences
        cli._stream_delta(ANSWER[i:i + 7])
    cli._flush_stream()
    shown = _plain("\n".join(emitted))
    if mode == "raw":
        assert r"If $x \leq y$ then \alpha \to \beta" in shown and "≤" not in shown
    else:
        assert [m for m in MATH if m not in shown] == []


@pytest.mark.parametrize("mode", ["strip", "render"])
def test_settled_answer_shows_math_as_symbols(mode):
    from cli import _render_final_assistant_content

    out = io.StringIO()
    Console(file=out, width=100, color_system=None).print(_render_final_assistant_content(ANSWER, mode=mode))
    shown = _plain(out.getvalue())
    assert "x ≤ y then α → β" in shown and "Last ∞" in shown and r"$x \leq y$" in shown
