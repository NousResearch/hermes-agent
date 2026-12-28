"""#176718: a judge model the user named is never replaced by the model doing the work. Real config and HTTP."""

import http.server
import json
import threading

import pytest

from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli.config import get_config_path
from hermes_cli.goals import judge_goal
from hermes_cli.kanban_db_connect import connect_closing
from tests.gateway.test_session_kanban_turn_recovery import _Agent, _claimed_frame


@pytest.fixture
def endpoint():
    """Serves worker-A and judge-C (both say done); judge-B fails with 503."""
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
            asked.append(model)
            self.send_response(503 if model == "judge-B" else 200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            text = json.dumps({"verdict": "done", "reason": "looks finished"})
            self.wfile.write(json.dumps({"error": {"message": "down"}} if model == "judge-B" else {
                "id": "x", "object": "chat.completion", "created": 1, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": "stop"}]}).encode())

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", asked
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(("case", "expect_asked", "expect_verdict"), [
    ("down", ["judge-B"], "continue"),
    ("model-only", ["judge-B"], "continue"),
    ("provider-only", [], "continue"),
    ("no-credentials", [], "continue"),
    ("listed-fallback", ["judge-B", "judge-C"], "done"),
    ("no-credentials, listed-fallback", ["judge-C"], "done"),
    ("automatic", ["worker-A"], "done"),
])
def test_the_working_model_never_stands_in_for_a_named_judge(endpoint, monkeypatch, case, expect_asked, expect_verdict):
    url, asked = endpoint
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    route = {"provider": "custom", "base_url": url, "api_key": "k"}
    judge, backup = {**route, "model": "judge-B"}, [{**route, "model": "judge-C"}]
    auxiliary = {"transient_retries": 0, **{
        "down": {"goal_judge": judge},
        "model-only": {"goal_judge": {"model": "judge-B"}},
        "provider-only": {"goal_judge": {"provider": "openrouter"}},
        "no-credentials": {"goal_judge": {"provider": "openrouter", "model": "judge-B"}},
        "listed-fallback": {"goal_judge": {**judge, "fallback_chain": backup}},
        "no-credentials, listed-fallback": {
            "goal_judge": {"provider": "openrouter", "model": "judge-B", "fallback_chain": backup}},
        "automatic": {},
    }[case]}
    get_config_path().write_text(json.dumps({
        "model": {**route, "default": "worker-A"}, "fallback_providers": [{**route, "model": "worker-D"}],
        "auxiliary": auxiliary}), encoding="utf-8")

    verdict, _reason, _parse_failed, _wait, unavailable = judge_goal("ship it", "I shipped it.")
    assert (asked, verdict, unavailable) == (expect_asked, expect_verdict, expect_verdict != "done")


@pytest.mark.parametrize(("worker", "turns", "status", "exit_code"), [
    ("finishes", 2, "done", 0),
    ("never finishes", 5, "blocked", 0),
    ("hits its quota", 2, "running", kb.KANBAN_RATE_LIMIT_EXIT_CODE),  # requeued without counting a failure
])
def test_a_goal_card_is_not_abandoned_while_its_named_judge_is_down(
    tmp_path, monkeypatch, endpoint, worker, turns, status, exit_code,
):
    """The managed worker exited 0 with its card still running: a protocol violation, blocked after three."""
    url, asked = endpoint
    path, context, frame = _claimed_frame(tmp_path, monkeypatch, goal_mode=True)
    frame["policy"]["kanban_json"] = json.dumps({**context, "goal_max_turns": 9})
    route = {"provider": "custom", "base_url": url, "api_key": "k"}
    get_config_path().write_text(json.dumps({
        "model": {**route, "default": "worker-A"},
        "auxiliary": {"transient_retries": 0, "goal_judge": {**route, "model": "judge-B"}}}), encoding="utf-8")

    class Worker(_Agent):
        def run_conversation(self, message, **kwargs):
            if self.calls and worker == "finishes":
                with connect_closing(path) as conn:
                    assert kb.complete_task(conn, context["task_id"], summary="ok", expected_run_id=context["run_id"])
            return super().run_conversation(message, **kwargs)

    later = {"failed": True, "failure_reason": "rate_limit"} if worker == "hits its quota" else {"completed": True}
    agent = Worker([{"completed": True, "final_response": "Half of it is in."},
                    *({**later, "final_response": "More of it is in."} for _ in range(8))])
    session_kanban.run_worker_turns(agent, frame, [])

    with connect_closing(path) as conn:
        card, run = kb.get_task(conn, context["task_id"]), kb.list_runs(conn, context["task_id"])[-1]
    assert (len(agent.calls), card.status, session_kanban.worker_exit_code(path, context)) == (turns, status, exit_code)
    assert set(asked) == {"judge-B"}
    assert "judge says" not in agent.calls[1][0]
    assert status != "blocked" or "auxiliary.goal_judge" in run.summary
