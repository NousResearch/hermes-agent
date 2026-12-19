"""Exercise the Herdr skill through its CLI boundary without a server or model."""

import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock, patch

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "optional-skills/autonomous-ai-agents/herdr/scripts/coordinate.py"
spec = importlib.util.spec_from_file_location("herdr_coordinate", SCRIPT)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class FakeHerdr:
    def __init__(self):
        self.calls = []
        self.agents = {}
        self.panes = {}
        self.barrier = None
        self.fail_tab = False
        self.transcript = "status OK"

    def __call__(self, argv, **kwargs):
        assert argv[:3] == ["herdr", "--session", "review"]
        assert not kwargs.get("shell")
        assert kwargs["timeout"] > 0
        args = argv[3:]
        self.calls.append(args)
        handlers = {
            ("agent", "list"): lambda _: {"agents": list(self.agents.values())},
            ("workspace", "create"): self.create,
            ("tab", "create"): self.create,
            ("agent", "start"): self.start,
            ("agent", "get"): lambda a: {"agent": self.agents[a[2]]},
            ("agent", "prompt"): self.prompt,
        }
        if args[:2] == ["agent", "read"]:
            assert args[2] in self.panes
            return subprocess.CompletedProcess(argv, 0, self.transcript, "")
        if self.fail_tab and args[:2] == ["tab", "create"]:
            return subprocess.CompletedProcess(argv, 1, "", "tab refused")
        result = handlers[tuple(args[:2])](args)
        return subprocess.CompletedProcess(argv, 0, json.dumps({"result": result}), "")

    def create(self, args):
        assert "--no-focus" in args
        if args[0] == "tab":
            assert args[args.index("--workspace") + 1] == "w7"
        pane = f"w7:p{len(self.panes) + 8}"
        self.panes[pane] = {"workspace_id": "w7", "pane_id": pane, "terminal_id": "term_" + pane}
        return {"root_pane": self.panes[pane]}

    def start(self, args):
        name = args[2]
        pane = args[args.index("--pane") + 1]
        self.agents[name] = dict(self.panes[pane], name=name, agent=args[args.index("--kind") + 1],
                                 interactive_ready=True, agent_status="idle")
        return {"agent": self.agents[name]}

    def prompt(self, args):
        assert args[4:] == ["--wait", "--timeout", "120000"]
        if self.barrier:
            self.barrier.wait(timeout=5)
        if args[3] == "stalled":
            raise subprocess.TimeoutExpired(args, 130)
        agent = next(a for a in self.agents.values() if a["pane_id"] == args[2])
        agent["agent_status"] = "blocked" if args[3] == "approval" else "done"
        return {"agent": agent}


@pytest.fixture
def server(monkeypatch):
    fake = FakeHerdr()
    monkeypatch.setattr(helper.subprocess, "run", fake)
    return fake


def invoke(capsys, *args, text=""):
    with patch.object(sys, "argv", ["coordinate.py", "--session", "review", *args]), \
            patch.object(sys, "stdin", io.StringIO(text)):
        code = helper.main()
    captured = capsys.readouterr()
    return code, json.loads(captured.out or captured.err)


def plan(tmp_path, *prompts):
    path = tmp_path / "tasks.json"
    tasks = [{"name": f"worker{i}", "kind": "hermes", "cwd": str(tmp_path), "prompt": prompt}
             for i, prompt in enumerate(prompts)]
    path.write_text(json.dumps(tasks), encoding="utf-8")
    return str(path)


def test_concurrent_dispatch_and_targeted_follow_up(server, tmp_path, capsys):
    server.barrier = threading.Barrier(2)
    prompt = "Review 'changes'\nReport $(example) as text."
    code, data = invoke(capsys, "run", plan(tmp_path, prompt, "approval"))
    assert code == 1
    first, second = data["agents"]
    assert first["status"] == "done"
    assert "output" not in first and "excerpt" not in first
    assert second["status"] == "blocked"
    assert second["pane_id"] == "w7:p9"
    assert ["agent", "read", "w7:p9", "--source", "visible", "--lines", "100"] in server.calls
    assert any(call[2:4] == ["w7:p8", prompt] for call in server.calls)
    server.barrier = None
    server.calls.clear()
    assert invoke(capsys, "collect", "worker0", "worker1")[0] == 1
    assert invoke(capsys, "prompt", "worker1", "w7:p9", text="go")[0] == 1
    assert invoke(capsys, "prompt", "worker0", "w7:p9", text="wrong")[0] == 1
    assert invoke(capsys, "prompt", "worker0", "w7:p8", text="evidence?")[0] == 0
    sent = [c[2:4] for c in server.calls if c[:2] == ["agent", "prompt"]]
    assert sent == [["w7:p8", "evidence?"]]


def test_grok_rechecks_readiness_after_startup(server, tmp_path):
    def show_dialog(_seconds):
        server.agents["worker"]["interactive_ready"] = False
        server.agents["worker"]["agent_status"] = "blocked"

    with patch.object(helper.time, "sleep", side_effect=show_dialog):
        row, = helper.Herdr("review", 120, 100).run([
            dict(kind="grok", name="worker", cwd=str(tmp_path), prompt="test")
        ])
    assert row["status"] == "blocked"
    assert not any(call[:2] == ["agent", "prompt"] for call in server.calls)


def test_ambiguous_delivery_never_retried(server, tmp_path, capsys):
    code, data = invoke(capsys, "run", plan(tmp_path, "stalled"))
    assert code == 1
    assert data["agents"][0]["delivery"] == "unconfirmed"
    assert "output" not in data["agents"][0]
    assert sum(c[:2] == ["agent", "prompt"] for c in server.calls) == 1


def test_partial_layout_preserves_handles_without_starting_workers(server, tmp_path, capsys):
    server.fail_tab = True
    code, data = invoke(capsys, "run", plan(tmp_path, "first", "second", "third"))
    assert code == 1
    assert data["agents"][0]["pane_id"] == "w7:p8"
    assert "exited 1" in data["agents"][1]["error"]
    assert "tab refused" not in json.dumps(data)
    assert "Skipped" in data["agents"][2]["error"]
    assert not server.agents


@pytest.mark.parametrize("bad", ["--session=other", "", "input\x1b", "input\rmore"])
def test_invalid_later_task_has_no_side_effects(server, tmp_path, capsys, bad):
    assert invoke(capsys, "run", plan(tmp_path, "ok", bad))[0] == 1
    assert not server.calls


def test_name_collision_before_layout(server, tmp_path, capsys):
    server.agents["worker0"] = {"name": "worker0"}
    assert invoke(capsys, "run", plan(tmp_path, "ok"))[0] == 1
    assert server.calls == [["agent", "list"]]


@pytest.fixture
def workflow(monkeypatch):
    monkeypatch.setitem(sys.modules, "coordinate", helper)
    workflow_spec = importlib.util.spec_from_file_location("herdr_workflow", SCRIPT.with_name("workflow.py"))
    module = importlib.util.module_from_spec(workflow_spec)
    workflow_spec.loader.exec_module(module)
    monkeypatch.setattr(module.shutil, "which", lambda name: name)
    return module


def test_role_routing_and_shared_quota(workflow):
    assert [workflow.route(r, set()) for r in ("implement", "parallel", "research", "review")] == [
        "claude", "grok", "agy", "codex"]
    assert workflow.route("implement", {"claude"}) == "grok"
    assert workflow.route("parallel", {"grok"}) == "claude"
    with pytest.raises(ValueError):
        workflow.route("parallel", {"grok"}, "cursor")
    with pytest.raises(ValueError):
        workflow.plan([{"role": "review", "kind": "openrouter", "cwd": str(ROOT), "prompt": "test"}], set())
    with pytest.raises(ValueError):
        workflow.route("implement", {"claude", "grok", "codex", "agy"})


@pytest.mark.parametrize("role,kind,flags", [
    ("review", "codex", ["--", "--sandbox", "read-only"]),
    ("research", "agy", ["--", "--mode", "plan"]),
    ("review", "grok", ["--", "--permission-mode", "plan"]),
    ("implement", "claude", []),
])
def test_worker_launch_modes(workflow, server, tmp_path, role, kind, flags):
    job = dict(name="worker", role=role, kind=kind, cwd=str(tmp_path), prompt="check")
    with patch.object(helper.time, "sleep"):
        helper.Herdr("review", 120, 100).run([workflow.request(job)])
    start, = [call for call in server.calls if call[:2] == ["agent", "start"]]
    assert start[7:] == flags


def test_quota_signal_suggests_handoff_without_replaying(workflow, tmp_path):
    job = {"role": "review", "kind": "codex", "cwd": str(tmp_path), "prompt": "check"}
    client = Mock()
    client.run.return_value = [{"status": "idle", "delivery": "settled", "output": "You've hit your usage limit"}]
    workflow.execute(client, [job], set())
    assert job["state"] == "check_quota"
    assert job["suggested_kind"] == "claude"
    assert client.run.call_count == 1


def test_real_worktrees_preserve_local_edits_and_review_each_change(workflow, tmp_path):
    repo = tmp_path / "project with spaces"
    repo.mkdir()

    def git(*args):
        return workflow.git(repo, *args)

    git("init", "-q")
    (repo / "base").write_text("committed")
    git("add", "base")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "-c", "commit.gpgSign=false", "commit", "-qm", "base")
    (repo / "base").write_text("local changes")
    jobs = workflow.plan([{"cwd": str(repo), "role": role, "prompt": "add one file"}
                          for role in ("implement", "parallel")], set())
    assert all(j["source_dirty"] for j in jobs)
    assert len(git("worktree", "list").splitlines()) == 1

    class Team:
        def agents(self):
            return []

        def run(self, requests):
            for task in requests:
                tree = Path(task["cwd"])
                assert (tree / "base").read_text() == "committed"
                if task["kind"] == "codex":
                    assert (tree / "new").read_text() in ("claude", "grok")
                    assert "Read-only" in task["prompt"]
                else:
                    (tree / "new").write_text(task["kind"])
            return [{"status": "done", "delivery": "settled", "output": "report"} for task in requests]

    workflow.execute(Team(), jobs, set())
    assert jobs[0]["worktree"] != jobs[1]["worktree"]
    assert (repo / "base").read_text() == "local changes"
    assert not (repo / "new").exists()
    for job in jobs:
        assert job["review"]["kind"] == "codex"
        assert job["review"]["state"] == "settled"
        assert "new" in job["changes"]


@pytest.mark.parametrize("state", ["blocked", "unknown", "working"])
def test_unsettled_output_never_enters_review(workflow, state):
    job = {}
    workflow.assess(job, {"status": state, "output": "unclear", "delivery": "settled"})
    assert job["state"] != "settled"


def test_transcript_is_private_by_default_and_filtered_on_request(server, tmp_path, capsys):
    server.transcript = ("Tests passed\nAuthorization: Bearer specimen\nuser@example.invalid\n"
                         "https://example.invalid/?private=yes\n/home/secret/notes\n"
                         "API_KEY=sample\npassword: two words\n\u001b[31mhidden")
    code, result = invoke(capsys, "run", plan(tmp_path, "sensitive prompt"))
    assert code == 0
    assert "sensitive prompt" not in json.dumps(result)
    assert "Tests passed" not in json.dumps(result)
    assert "Tests passed" not in json.dumps(invoke(capsys, "collect", "worker0"))
    _, result = invoke(capsys, "collect", "--excerpt", "worker0")
    assert result["agents"][0]["excerpt"].splitlines() == ["Tests passed"] + ["[withheld]"] * 7
    assert invoke(capsys, "collect", "--excerpt", "worker0", "worker1")[0] == 1
    server.transcript = "-----BEGIN PRIVATE KEY-----\nshort secret value"
    assert invoke(capsys, "collect", "--excerpt", "worker0")[1]["agents"][0]["excerpt"] == "[withheld]"


def test_reports_do_not_echo_local_data_or_nested_reviews(workflow, tmp_path, capsys):
    job = dict(role="review", kind="codex", cwd=str(tmp_path), prompt="private note")
    plan_file = tmp_path / "local.json"
    plan_file.write_text(json.dumps([job]))
    with patch.object(sys, "argv", ["workflow.py", "--preview", str(plan_file)]):
        assert workflow.main() == 0
    output = capsys.readouterr().out
    assert "private note" not in output and str(tmp_path) not in output
    assert json.loads(output)["jobs"] == [{"role": "review", "kind": "codex"}]
    review = job.copy()
    row = dict(delivery="settled", status="done", output="private transcript")
    for task in (job, review):
        workflow.assess(task, row)
    job.update(review=review, changes=" M private/file")
    public = workflow.public_job(job)
    assert public["review"]["state"] == "settled"
    assert "private" not in json.dumps(public)
    assert str(tmp_path) not in json.dumps(public)
