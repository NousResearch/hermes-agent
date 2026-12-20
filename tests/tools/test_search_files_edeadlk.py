"""Regression tests for rg exit 2 on macOS iCloud EDEADLK in files mode (#172542)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from tools.builtin.files.search import Searcher, _parse_search_output


def _make_searcher(stdout: str, exit_code: int) -> Searcher:
    shell = MagicMock()
    shell.resolve_command.return_value = "rg"
    shell.quote.side_effect = lambda s: f"'{s}'"
    shell.quote_native.side_effect = lambda s: f"'{s}'"
    searcher = Searcher(shell)
    searcher._run_rg_bounded = MagicMock(
        return_value=SimpleNamespace(exit_code=exit_code, stdout=stdout, timed_out=False)
    )
    searcher._search_directories_with_find = MagicMock(return_value=([], None))
    return searcher


def test_search_files_keeps_matches_when_rg_exits_2_on_edeadlk(tmp_path):
    stdout = (
        f"{tmp_path / 'a.py'}\n"
        f"{tmp_path / 'b.py'}\n"
        "rg: Resource deadlock avoided (os error 11)\n"
        "rg: Resource deadlock avoided (os error 11)\n"
    )
    searcher = _make_searcher(stdout, exit_code=2)
    result = searcher._search_files_rg("*", str(tmp_path), limit=50, offset=0, order="discovery")

    assert result.error is None
    assert result.total_count == 2
    assert len(result.files) == 2
    assert result.warning and "Resource deadlock avoided" in result.warning


def test_search_files_still_fails_closed_on_rg_flag_error(tmp_path):
    stdout = f"{tmp_path / 'a.py'}\nrg: unrecognized flag --bad-flag\n"
    searcher = _make_searcher(stdout, exit_code=2)
    result = searcher._search_files_rg("*", str(tmp_path), limit=50, offset=0, order="discovery")

    assert result.error is not None
    assert "unrecognized flag" in result.error


def test_search_files_edeadlk_with_no_matches_warns(tmp_path):
    stdout = "rg: Resource deadlock avoided (os error 11)\n"
    searcher = _make_searcher(stdout, exit_code=2)
    result = searcher._search_files_rg("*", str(tmp_path), limit=50, offset=0, order="discovery")

    assert result.error is None
    assert result.total_count == 0
    assert result.warning and "Resource deadlock avoided (os error 11)" in result.warning
    assert "readable part" not in result.warning


def test_parse_search_output_edeadlk_no_payload_surfaces_error():
    raw = SimpleNamespace(exit_code=2, stdout="rg: Resource deadlock avoided (os error 11)\n", timed_out=False)
    result = _parse_search_output(raw, limit=50, offset=0, output_mode="content", context=0)

    assert result.error is not None
    assert "Resource deadlock avoided" in result.error
