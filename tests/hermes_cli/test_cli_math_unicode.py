"""``$...$`` math in a terminal answer shows as symbols; everything a user would copy stays as written."""

import io
import re

import pytest
from rich.console import Console

MATH = [
    (r"If $x \leq y$ then $\alpha \to \beta$.", "If x ≤ y then α → β."),
    (r"| $p \geq q$ | $395k vs $483k |", "p ≥ q"),
]
# Commands, code, paths, prices, and math the table cannot name in full.
AS_WRITTEN = [
    r'grep "\in" file and grep "$DIR\in" "$OUT"', r"C:\Program Files (x86)\in and C:\in\data", r"cd $HOME\in then $x",
    r"$env:TEMP\in;$env:PATH", r"see `$x \leq y$` and ``$a \to b$``", r"$395k \to $483k", r"$\frac{a}{b} \leq 1$",
    r"\alpha outside math",
]
ANSWER = "\n\n".join([m for m, _ in MATH] + AS_WRITTEN) + "\n\n```tex\n$x \\leq y$ fenced\n```\n\n    $x \\leq y$ indented"


@pytest.mark.parametrize("streamed", [True, False])
@pytest.mark.parametrize("mode", ["strip", "render", "raw"])
def test_answer_shows_math_as_symbols_and_nothing_else_changes(monkeypatch, mode, streamed):
    import cli as climod

    if streamed:
        rows = []
        cli = climod.HermesCLI.__new__(climod.HermesCLI)
        cli.show_reasoning = cli.show_timestamps = False
        cli.final_response_markdown = mode
        cli._reset_stream_state()
        monkeypatch.setattr(climod, "_cprint", rows.append)
        for i in range(0, len(ANSWER), 7):  # chunks split macros and fences
            cli._stream_delta(ANSWER[i:i + 7])
        cli._flush_stream()
        shown = "\n".join(rows)
    else:
        out = io.StringIO()
        Console(file=out, width=120, color_system=None).print(climod._render_final_assistant_content(ANSWER, mode=mode))
        shown = out.getvalue()
    shown = re.sub(r" +", " ", re.sub(r"\x1b\[[0-9;]*m", "", shown))

    def drawn(text: str) -> str:
        return text.replace("`", "") if mode == "strip" or (mode == "render" and not streamed) else text

    assert [want for raw, want in MATH if (raw if mode == "raw" else want) not in shown] == []
    assert [text for text in AS_WRITTEN if drawn(text) not in shown] == []
    assert r"$x \leq y$ fenced" in shown and r"$x \leq y$ indented" in shown
