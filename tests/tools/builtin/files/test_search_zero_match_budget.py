"""The hint probes after a 0-match content search share one time budget.

Each probe re-reads the whole tree. With 30s allowed to each, a search that found nothing in a tree rg needs
37s to read went on for more than a minute after its answer was known.
"""

import json
import shutil

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files import search as search_module
from tools.builtin.files import tool as file_tool
from tools.builtin.files.models import ExecuteResult
from tools.builtin.files.operations import ShellFileOperations

pytestmark = [pytest.mark.platforms("linux"), pytest.mark.skipif(not shutil.which("rg"), reason="needs ripgrep")]

PATTERN = "needle.*gone"  # regex metacharacters, so all three probes apply


@pytest.fixture
def ops(tmp_path):
    return ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))


class _Clock:
    """Stands in for the search module's ``time``: each fake rg run moves it forward."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


def _fake_probes(ops, monkeypatch, *, seconds, result=None):
    clock, timeouts = _Clock(), []

    def run(words, fetch_limit, timeout, **_kwargs):
        timeouts.append(timeout)
        clock.now += min(seconds, timeout)
        return result or ExecuteResult(stdout="", exit_code=124 if seconds > timeout else 1)

    monkeypatch.setattr(search_module, "time", clock)
    monkeypatch.setattr(ops.searcher, "_run_rg_bounded", run)
    return clock, timeouts


def test_slow_probes_stop_at_the_shared_budget(ops, monkeypatch, tmp_path):
    clock, timeouts = _fake_probes(ops, monkeypatch, seconds=30)

    assert ops.searcher._zero_match_probe(PATTERN, str(tmp_path), None) == (None, True)
    assert timeouts == [ops.searcher._ZERO_MATCH_PROBE_BUDGET_S]
    assert clock.now == ops.searcher._ZERO_MATCH_PROBE_BUDGET_S


def test_each_probe_gets_what_the_earlier_ones_left(ops, monkeypatch, tmp_path):
    _clock, timeouts = _fake_probes(ops, monkeypatch, seconds=2)

    assert ops.searcher._zero_match_probe(PATTERN, str(tmp_path), None) == (None, True)
    assert timeouts == [5, 3, 1]  # the last one needed 2s


def test_a_cut_off_probe_reports_its_count_as_a_lower_bound(ops, monkeypatch, tmp_path):
    partial = ExecuteResult(stdout="src/a.py:3\n[Command timed out after 5s]", exit_code=124)
    _fake_probes(ops, monkeypatch, seconds=30, result=partial)

    hint, cut_off = ops.searcher._zero_match_probe(PATTERN, str(tmp_path), None)

    assert "at least 3 case-insensitive match(es) in 1 file(s): src/a.py" in hint
    assert cut_off


@pytest.mark.parametrize(("name", "pattern", "text", "hint"), [
    ("a.txt", PATTERN, "NEEDLE is GONE", "1 case-insensitive match(es)"),
    (".hidden/a.txt", PATTERN, "needle is gone", "hidden or gitignored file(s)"),
    ("a.txt", "row[0]", "row[0]", "1 literal match(es)"),
])
def test_an_ordinary_tree_keeps_its_hints(ops, tmp_path, name, pattern, text, hint):
    target = tmp_path / name
    target.parent.mkdir(exist_ok=True)
    target.write_text(text + "\n")

    result = ops.search(pattern, path=str(tmp_path))

    assert result.total_count == 0 and hint in result.warning
    assert not result.probes_cut_off


@pytest.mark.parametrize("cut_off", [True, False])
def test_the_completeness_check_is_skipped_only_after_cut_off_probes(tmp_path, monkeypatch, cut_off):
    """Without a hint the tool goes on to count hidden matches, a further pass of up to 30s over the same tree."""
    (tmp_path / "a.txt").write_text("hay\n")
    task = f"zero-match-{cut_off}"
    searcher = file_tool._get_file_ops(task_id=task).searcher
    real, follow_ups = searcher._run_rg_bounded, []

    def run(words, fetch_limit, timeout, **kwargs):
        if "--count-matches" in words:
            return ExecuteResult(stdout="", exit_code=124 if cut_off else 1)
        if any("--with-filename" in word and "--no-ignore" in word for word in words):
            follow_ups.append(timeout)
        return real(words, fetch_limit, timeout, **kwargs)

    monkeypatch.setattr(searcher, "_run_rg_bounded", run)
    answer = json.loads(file_tool.search_tool(pattern=PATTERN, path=str(tmp_path), task_id=task))

    assert answer["total_count"] == 0
    assert len(follow_ups) == (0 if cut_off else 1)
    assert ("Hidden and gitignored files were not verified." in answer["complete"]) is cut_off
    assert "probes_cut_off" not in answer
