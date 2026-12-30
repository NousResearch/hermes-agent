from __future__ import annotations

from pathlib import Path

from hermes_cli import update_finish


def test_main_returns_nonzero_on_corrupt_takeover_context(tmp_path: Path, capsys) -> None:
    ctx = tmp_path / "context.json"
    res = tmp_path / "result.json"
    ctx.write_text("{bad", encoding="utf-8")

    code = update_finish.main(ctx, res)
    assert code == 1
    assert "invalid takeover context" in capsys.readouterr().err
