"""When a skill review is due: at a sign that something was learned, cheaply in a short chat, rarely in a long one."""
import json
import types

import pytest

from agent.review_evidence import learnable_evidence, user_lines
from agent.review_signals import memory_joins_skill_review, skill_review_due
from hermes_cli.goals import CONTINUATION_PROMPT_TEMPLATE
from session_rules.turns import SUMMARY_PREFIX


def _user(text="next"):
    return {"role": "user", "content": text}


def _call(tool, result='{"output": "ok", "exit_code": 0}', **args):
    call_id = f"{tool}-{len(result)}-{len(json.dumps(args))}"
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]},
        {"role": "tool", "tool_call_id": call_id, "content": result}]


WRITE = _call("write_file", '{"success": true}', path="updates/van.md", content="x")
ARCHIVE = _call("patch", '{"success": true}', path="archive/van.md", old_string="a", new_string="b")
RESOLVED = _call("write_file", '{"resolved_path": "/w/updates/van.md"}\nProject notes', path="updates/van.md", content="x")
NOTES = _call("write_file", '{"resolved_path": "/w/notes.md"}', path="/w/notes.md", content="v")
API = _call("write_file", path="/w/api/README.md", content="v")
CD_API = _call("terminal", '{"exit_code": 0, "cwd": "/w/api"}', command="cd /w/api && echo x > README.md")
CD_WEB = _call("terminal", '{"exit_code": 0, "cwd": "/w/web"}', command="cd /w/web && echo x > README.md")
ENTER_API = _call("terminal", '{"exit_code": 0, "cwd": "/w/api"}', command="cd /w/api")
SHELL_WRITE = _call("terminal", command="echo x > README.md")
FAILED = _call("terminal", '{"output": "E21", "exit_code": 2}', command="push a")
CODEX_WRITE = _call("apply_patch", "apply_patch status=completed, 1 change(s)", changes=[{"kind": "update", "path": "/w/notes.md"}])
CODEX_FAILED_PATCH = _call("apply_patch", "apply_patch status=failed, 1 change(s)", changes=[{"kind": "update", "path": "/w/a.md"}])
READ = _call("terminal", '{"exit_code": 0, "output": "x"}', command="cat config.yaml 2>/dev/null; sed -n '1,9p' app.py")
COMPARED = _call("terminal", command="awk '$3 > 10' may.csv; python3 -c \"print(read_csv('may.csv')[lambda d: d.n > 5.5].to_dict())\"")
DATED = _call("terminal", command="sort may.csv > 2026-05.csv")
GOAL_STEP = "[Thu 09:00] " + CONTINUATION_PROMPT_TEMPLATE.format(goal="write the report")
CODEX_FAILED = _call("exec_command", '{"exit_code": 1, "output": "E21"}', command="push a")


@pytest.mark.parametrize("messages, signs", [
    ([_user(), *WRITE, _user("shorter please"), *WRITE], ("redo",)),
    ([_user(), *WRITE, _user(), *ARCHIVE], ()),
    ([_user(), *RESOLVED, _user(), *_call("terminal", command="echo x > ./updates/van.md")], ("redo",)),
    ([_user(), *WRITE, _user(), *_call("terminal", command="echo x > archive/van.md")], ()),
    ([_user(), *RESOLVED, _user(), *_call("patch", path="/w/updates/van.md")], ("redo",)),
    ([_user(), *_call("patch", '{"resolved_path": "/w/api/README.md"}', path="README.md"),
      _user(), *_call("patch", '{"resolved_path": "/w/web/README.md"}', path="README.md")], ()),
    ([_user(), *_call("terminal", command="echo x > README.md", workdir="/w/api"),
      _user(), *_call("exec_command", command="echo x > README.md", cwd="/w/web")], ()),
    # Unknown directory. Match the whole relative path in either order.
    ([_user(), *NOTES, _user(), *_call("terminal", command="sed -i s/v/y/ notes.md")], ("redo",)),
    ([_user(), *_call("terminal", command="echo x > notes.md"), _user(), *NOTES], ("redo",)),
    ([_user(), *API, _user(), *_call("terminal", command="echo x > web/README.md")], ()),
    ([_user(), *_call("terminal", command="echo x > api/README.md"), _user(), *API], ("redo",)),
    ([_user(), *_call("terminal", command="echo x > pi/README.md"), _user(), *API], ()),
    ([_user(), *API, _user(), *_call("execute_code", code="open('api/README.md', 'w').write('y')")], ("redo",)),
    ([_user(), *_call("execute_code", code="open('notes.md', 'w').write('x')"), _user(), *NOTES], ("redo",)),
    ([_user(), *_call("apply_patch", changes=[{"path": "api/README.md"}]), _user(),
      *_call("exec_command", command="echo y > README.md", cwd="/w/api")], ("redo",)),
    ([_user(), *_call("patch", '{"resolved_path": "/w/notes.md"}', path="/w/link.md"),
      _user(), *_call("terminal", command="echo y > link.md")], ("redo",)),
    ([_user(), *_call("terminal", command="echo y > link.md"), _user(),
      *_call("patch", '{"resolved_path": "/w/notes.md"}', path="/w/link.md")], ("redo",)),
    ([_user(), *_call("patch", '{"resolved_path": "/w/notes.md"}', path="link.md"), _user(),
      *_call("terminal", workdir="/w", command="echo y > link.md")], ("redo",)),
    ([_user(), *_call("patch", '{"resolved_path": "/w/notes.md"}', path="link.md"), _user(),
      *_call("patch", '{"resolved_path": "/other/notes.md"}', path="link.md")], ()),
    ([_user(), *_call("patch", '{"resolved_path": "/w/notes.md"}', path="link.md"), _user(),
      *_call("write_file", '{"resolved_path": "/other/link.md"}', path="other-link.md")], ()),
    ([_user(), *_call("write_file", '{"resolved_path": "/w/link.md"}', path="/w/link.md"), _user(),
      *_call("patch", '{"resolved_path": "/w/notes.md"}', path="/w/link.md")], ()),
    ([_user(), *API, _user(), *_call("terminal", workdir="api", command="echo y > README.md")], ("redo",)),
    ([_user(), *API, _user(), *_call("terminal", workdir="web", command="echo y > README.md")], ()),
    ([_user(), *NOTES, _user(), *_call("terminal", workdir=".", command="echo y > notes.md")], ("redo",)),
    ([_user(), *NOTES, _user(), *_call("terminal", workdir="/w", command="cd . && echo y > notes.md")], ("redo",)),
    ([_user(), *NOTES, _user(), *_call("terminal", command="cd api && cd .. && echo y > notes.md")], ("redo",)),
    ([_user(), *API, _user(), *_call("terminal", command="echo y > ~/api/README.md")], ("redo",)),
    ([_user(), *_call("apply_patch", changes=[{"path": "~/api/README.md"}]), _user(),
      *_call("terminal", command="echo y > ~/api/README.md")], ("redo",)),
    ([_user(), *API, _user(), *_call("terminal", workdir="/w/web", command='echo y > "$PWD/README.md"')], ()),
    ([_user(), *NOTES, _user(), *_call("terminal", workdir="/w", command='echo y > "$PWD/notes.md"')], ("redo",)),
    # Only a change of directory appears in the terminal result. It describes where the command ended.
    ([_user(), *CD_API, _user(), *API], ("redo",)),
    ([_user(), *CD_API, _user(), *CD_WEB], ()),
    ([_user(), *API, _user(), *_call("terminal", '{"cwd": "/w/web"}', command='cd "$dest" && echo x > README.md')], ()),
    ([_user(), *CD_API, _user(), *_call("terminal", command="cd /w/api && echo y > README.md")], ("redo",)),
    ([_user(), *API, _user(), *_call("terminal", '{"cwd": "/w/web"}', workdir="/w/api",
                                    command="echo x > README.md && cd /w/web")], ("redo",)),
    ([_user(), *API, _user(), *_call("terminal", '{"cwd": "/w/web"}', workdir="/w/api",
                                    command="cd /w/web && echo x > README.md")], ()),
    ([_user(), *API, _user(), *_call("terminal", command="echo x > README.md", workdir="/w/web")], ()),
    ([_user(), *API, _user(), *_call("terminal", '{"cwd": "/w/api"}', command="echo y > README.md && cd api")], ()),
    ([_user(), *_call("terminal", '{"cwd": "/w/api"}', command="echo y > README.md && cd api"), _user(), *API], ()),
    ([_user(), *API, _user(), *_call("terminal", '{"cwd": "/w/api"}', command="echo y > api/README.md && cd api")], ("redo",)),
    ([_user(), *API, _user(), *_call("terminal", '{"cwd": "/w/web"}', command="echo y > README.md && cd /w/web")], ("redo",)),
    ([_user(), *API, _user(), *_call("terminal", command="cd api && echo x > README.md && cd ..")], ("redo",)),
    ([_user(), *NOTES, _user(), *_call("terminal", '{"cwd": "/w/api"}', command="cd api && echo y > ../notes.md")], ("redo",)),
    ([_user(), *NOTES, _user(), *_call("terminal", workdir="/w", command="(cd api && true) && echo y > notes.md")], ("redo",)),
    ([_user(), *NOTES, _user(), *_call("terminal", workdir="/w", command="true || cd api; echo y > notes.md")], ("redo",)),
    ([_user(), *NOTES, _user(), *_call("terminal", workdir="/w",
                                    command="python3 - <<'PY'\nopen('notes.md', 'w').write('y')\nPY")], ("redo",)),
    # An earlier cd persists, but a per-command workdir (including a cd inside it) does not.
    ([_user(), *ENTER_API, *SHELL_WRITE, _user(), *_call("write_file", path="/w/web/README.md")], ()),
    ([_user(), *ENTER_API, *_call("terminal", command="echo x > README.md", workdir="/w/web"),
      _user(), *SHELL_WRITE], ()),
    ([_user(), *ENTER_API, *_call("terminal", '{"cwd": "/w/web"}', command="cd /w/web", workdir="/w"),
      *SHELL_WRITE, _user(), *API], ("redo",)),
    ([_user(), *ENTER_API, *_call("execute_code", code="open('README.md','w').write('x')"),
      _user(), *_call("write_file", path="/w/web/README.md")], ()),
    # A matching file can be an input or belong to a separate command.
    ([_user(), *NOTES, _user(), *_call("terminal", command="echo x > other.md && cat notes.md")], ()),
    ([_user(), *NOTES, _user(), *_call("terminal", command="cat notes.md > other.md")], ()),
    ([_user(), *NOTES, _user(), *_call("terminal", command="cat other.md > notes.md")], ("redo",)),
    ([_user(), *_call("execute_code", code="with open('api/Release Notes.md', 'w') as f: f.write(a)"), _user(),
      *_call("execute_code", code="with open('web/Release Notes.md', 'w') as f: f.write(b)")], ()),
    # JSON escapes the accented letters in the first call.
    ([_user(), *_call("write_file", path=r"C:\work\résumé.md"), _user(),
      *_call("terminal", command="echo x > c:/work/résumé.md")], ("redo",)),
    ([_user(), *_call("terminal", command=r"echo x > C:\work\notes.md"), _user(),
      *_call("terminal", command=r"echo x > D:\work\notes.md")], ()),
    ([_user(), *_call("execute_code", code="open('out/oct.json','w').write(x)"), _user(),
      *_call("terminal", command="python fix.py > out/oct.json")], ("redo",)),
    ([_user(), *FAILED, *FAILED, *_call("terminal", command="push b")], ("recovery",)),
    ([_user(), *_call("skill_view", '{"success": true}', name="push"), *FAILED], ("skill_trouble",)),
    # The Codex app-server reports the same three under its own names.
    ([_user(), *CODEX_WRITE, _user(), *CODEX_WRITE], ("redo",)),
    ([_user(), *CODEX_WRITE, _user(), *_call("exec_command", command="echo x > notes.md", cwd="/w")], ("redo",)),
    ([_user(), *CODEX_WRITE, _user(), *_call("patch", patch="*** Begin Patch\n*** Update File: /w/notes.md\n@@\n-a\n+b\n*** End Patch")], ("redo",)),
    ([_user(), *CODEX_WRITE, _user(), *_call("patch", '{"files_modified": ["/w/notes.md", "/w/docs/notes.md"]}',
      patch="*** Begin Patch\n*** Delete File: notes.md\n*** Add File: docs/notes.md\n+x\n*** End Patch")], ()),
    ([_user(), *CODEX_WRITE, _user(), *_call("patch", '{"files_modified": ["/w/old.md", "/w/notes.md", "/w/a.md", "/w/b.md"]}',
      patch="*** Begin Patch\n*** Delete File: old.md\n*** Update File: notes.md\n@@\n-a\n+b\n"
            "*** Move File: a.md -> b.md\n*** End Patch")], ("redo",)),
    ([_user(), *CODEX_FAILED, *CODEX_FAILED, *_call("exec_command", command="push b")], ("recovery",)),
    ([_user(), *_call("mcp.hermes-tools.skill_view", '{"success": true}', name="push"), *CODEX_FAILED], ("skill_trouble",)),
    ([_user(), *CODEX_FAILED_PATCH, *CODEX_FAILED_PATCH, *CODEX_WRITE], ("recovery",)),
    # Reading a file twice is not writing it, and a row Hermes inserted does not start a new turn.
    ([_user(), *READ, _user(), *READ], ()),
    ([_user(), *COMPARED, _user(), *COMPARED], ()),
    ([_user(), *DATED, _user(), *DATED], ("redo",)),
    # A step of a /goal run that updates its file again is progress.
    ([_user(), *WRITE, _user(GOAL_STEP), *WRITE], ()),
    ([_user(), *CODEX_WRITE, {**_user(), "_todo_snapshot_synthetic": True}, *CODEX_WRITE], ()),
    # Ordinary follow-ups: another file, reading the same one, a single slip, a redo in an EARLIER turn.
    ([_user(), *WRITE, _user(), *_call("write_file", '{"success": true}', path="updates/door.md", content="x")], ()),
    ([_user(), *WRITE, _user(), *_call("terminal", command="wc -w updates/van.md")], ()),
    ([_user(), *FAILED, *_call("terminal", command="push b")], ()),
    ([_user(), *WRITE, _user(), *WRITE, _user("thanks")], ()),
])
def test_signs_are_read_from_what_the_last_turn_did(messages, signs):
    assert learnable_evidence(messages) == signs


def _need(iterations, messages):
    return skill_review_due(types.SimpleNamespace(
        _skill_nudge_interval=10, _iters_since_skill=iterations, valid_tool_names={"skill_manage"}), messages)


def test_short_chats_are_reviewed_early_and_long_ones_only_for_a_reason():
    def due(iterations, messages):
        return _need(iterations, messages)[0]

    redo, filler = [_user(), *WRITE, _user(), *WRITE], [_user(), {"role": "assistant", "content": "ok"}] * 50
    one_request, answered = [_user(), *WRITE], [_user(), *WRITE, _user("in the shed it is 40"), *FAILED]
    assert due(1, redo)
    assert not due(9, one_request) and due(10, one_request)
    assert not due(4, answered) and due(5, answered)
    assert not due(5, [_user(), *WRITE, _user(GOAL_STEP), *FAILED])  # nobody answered
    assert not due(9, filler + redo) and due(10, filler + redo)
    assert not due(39, filler + one_request) and due(40, filler + one_request)


def test_only_a_reply_without_a_sign_in_a_short_chat_asks_a_model_before_the_review():
    redo, filler = [_user(), *WRITE, _user(), *WRITE], [_user(), {"role": "assistant", "content": "ok"}] * 50
    answered, recovered = [_user(), *WRITE, _user("thanks")], [*FAILED, *FAILED, *_call("terminal", command="push b")]
    assert _need(5, answered) == (True, True)
    assert _need(1, redo) == (True, False)
    assert _need(10, redo) == _need(10, answered) == _need(10, filler + redo) == (True, False)
    assert _need(5, answered + recovered) == _need(1, redo + recovered) == (True, False)
    assert _need(1, answered) == (False, False)
    # A shell edit can omit the working directory even when the file tool used an absolute path.
    assert _need(2, [_user(), *NOTES, _user(), *_call("terminal", command="sed -i s/v/y/ notes.md")]) == (True, False)
    assert _need(2, [_user(), *CD_API, _user(), *CD_WEB]) == (False, False)
    independent = [_user(), *WRITE, _user(), *ARCHIVE]
    assert _need(4, independent) == (False, False)
    assert _need(5, independent) == (True, True)
    assert _need(10, independent) == (True, False)
    assert _need(10, filler + independent) == (False, False)
    # Only the tool result names the file behind the link.
    link = _call("patch", '{"resolved_path": "/w/updates/van.md"}', path="link.md")
    assert _need(5, [_user(), *link, _user(), *_call("patch", path="/w/updates/van.md")]) == (True, False)


def test_the_question_is_only_asked_about_everything_the_user_said():
    chat = [_user("write it"), *WRITE, _user("thanks")]
    skill = _user("[Tue 2026-12-29 14:00:00 PST] write it")
    assert user_lines(chat) == user_lines([skill, *chat[1:]]) == "- write it\n- thanks"
    hidden = {
        "answered a question": _call("clarify", questions=[{"question": "Which order?"}]),
        "refused, and why": [{"role": "tool", "tool_call_id": "x", "content": 'Denied. Reason given by the user: "never on Sundays".'}],
        "after a long paste": [_user("log line\n" * 200 + "always skip the header")],
        "in a picture": [{"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "x"}}]}],
        "before a compaction": [{"role": "user", "content": SUMMARY_PREFIX + "\nEarlier work."}],
        "too many": [_user("next")] * 20,
    }
    assert {why: user_lines([*rows, *chat]) for why, rows in hidden.items()} == dict.fromkeys(hidden, "")


def test_only_a_short_chat_takes_memory_along_in_its_skill_review():
    def joins(messages, **changed):
        agent = types.SimpleNamespace(**{"_memory_nudge_interval": 10, "_user_turn_count": 2, "_memory_store": object(), "_memory_enabled": True, "valid_tool_names": {"memory"},
                                         "_skip_memory": False, "skip_background_review": False, **changed})
        return memory_joins_skill_review(agent, messages)

    short, long = [_user()] * 3, [_user()] * 81
    assert joins(short) and not joins(long)
    assert not joins(short, _user_turn_count=10)  # memory's own review takes over, with its fuller instructions
    summary = {"role": "user", "content": SUMMARY_PREFIX + "\nEarlier work."}
    assert not joins([summary, *short])  # a long chat, compacted: the user turns counted are only what is left
    # Turned off, no store, no tool: a review must not start writing memory for a user who switched that off.
    assert not joins(short, _memory_nudge_interval=0)
    assert not joins(short, _memory_store=None)
    assert not joins(short, _memory_enabled=False)  # MEMORY.md off, user profile on
    assert not joins(short, valid_tool_names=set())
    assert not joins(short, _skip_memory=True)
    assert not joins(short, skip_background_review=True)
