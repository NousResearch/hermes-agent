"""``hermes -z`` exit-code contract: the outcome is judged from the turn result, not from
whether any text was printed (#111770 — an incomplete or failed run that left an explanation on
stdout used to exit 0, so scripts treated a half-done job as success)."""

from hermes_cli import oneshot


def _run(monkeypatch, tmp_path, response, result):
    usage = tmp_path / "usage.json"
    oneshot._write_usage_file(str(usage), dict(result))
    return oneshot._oneshot_exit_code(response, result), usage


def test_incomplete_run_with_text_exits_nonzero_and_reports_why(monkeypatch, tmp_path):
    import json

    partial = {"final_response": "Got as far as step 2.", "completed": False, "partial": True,
               "turn_exit_reason": "iteration_limit"}
    code, usage = _run(monkeypatch, tmp_path, "Got as far as step 2.", partial)
    assert code == 2
    report = json.loads(usage.read_text(encoding="utf-8"))
    assert report["completed"] is False and report["partial"] is True
    assert report["turn_exit_reason"] == "iteration_limit"

    interrupted = {"final_response": "Stopping.", "completed": False, "interrupted": True}
    code, usage = _run(monkeypatch, tmp_path, "Stopping.", interrupted)
    assert code == 130
    assert json.loads(usage.read_text(encoding="utf-8"))["interrupted"] is True

    failed = {"final_response": "Provider returned 401.", "completed": False, "failed": True}
    code, _ = _run(monkeypatch, tmp_path, "Provider returned 401.", failed)
    assert code == 2


def test_completed_run_still_exits_zero(monkeypatch, tmp_path):
    code, _ = _run(monkeypatch, tmp_path, "Paris.", {"final_response": "Paris.", "completed": True, "failed": False})
    assert code == 0


def test_exhausted_empty_replies_exit_one_though_the_notice_was_printed(monkeypatch, tmp_path):
    """The model returned nothing four times; stdout carries Hermes's own notice, not an answer."""
    from agent.turn_explainers import TurnExplainersMixin
    notice = TurnExplainersMixin._format_turn_completion_explanation("empty_response_exhausted", model="m")
    code, _ = _run(monkeypatch, tmp_path, notice, {"final_response": notice, "completed": True, "failed": False,
                                                   "turn_exit_reason": "empty_response_exhausted"})
    assert notice and code == 1
