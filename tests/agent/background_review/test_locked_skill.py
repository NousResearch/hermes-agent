"""A lesson the background review aims at a locked skill keeps following the native preference order.

The review fork's final reply is never published, so the old instruction "put the suggested change in
your summary instead" dropped the lesson. A locked skill is now treated like a skill that does not fit:
the prompts send the lesson on to an existing umbrella, a support file or a new class-level skill, the
review summary says where it went, a refused batch says that none of its operations was applied, and a
lesson that ended up nowhere still shows its refused change instead of vanishing.
"""

import json

import pytest

from agent import background_review as br

_SKILL = "---\nname: {name}\ndescription: Commit message rules.\n---\n# Style\n\n1. Use Conventional Commits.\n"
_RULE = "1. Use Conventional Commits."
_LESSON = "2. Write the commit summary in French and end with a Refs: <ticket> trailer."
_NEW_SKILL = ("---\nname: commit-ticket-conventions\ndescription: Use when writing this user's commit messages.\n"
              "---\n# Commit ticket conventions\n\n- " + _LESSON[3:] + "\n")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hh"
    for name in ("git-commit-style", "my-conventions"):
        (home / "skills" / name).mkdir(parents=True)
        (home / "skills" / name / "SKILL.md").write_text(_SKILL.format(name=name))
    monkeypatch.setenv("HERMES_HOME", str(home))
    from tools import skill_usage
    assert skill_usage.set_locked("git-commit-style", True)
    return home


def _patch(name, new=_RULE + "\n" + _LESSON):
    return {"action": "patch", "name": name, "old_string": _RULE, "new_string": new}


def _create(name="commit-ticket-conventions", content=_NEW_SKILL):
    return {"action": "create", "name": name, "content": content}


def _review(args, cid="call_1"):
    """The fork's call and the real skill_manage result for it."""
    from tools.skill_manager_tool import skill_manage
    result = skill_manage(**args) if "operations" not in args else skill_manage(
        action="patch", name=args.get("name", ""), operations=args["operations"])
    call = {"id": cid, "type": "function", "function": {"name": "skill_manage", "arguments": json.dumps(args)}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": cid, "content": result}]


def test_a_lesson_moved_to_a_new_skill_is_reported_where_it_went(home):
    locked = home / "skills/git-commit-style/SKILL.md"
    before = locked.read_text()
    messages = _review(_patch("git-commit-style")) + _review(_create(), "call_2")

    assert json.loads(messages[1]["content"])["_locked"] is True
    lock_line, created = br.summarize_background_review_actions(messages, [])
    assert "'git-commit-style'" in lock_line and "'commit-ticket-conventions'" in lock_line
    assert "Proposed" not in lock_line  # saved, so the refused text is not repeated
    assert "commit-ticket-conventions" in created and "created" in created
    assert locked.read_text() == before
    assert (home / "skills/commit-ticket-conventions/SKILL.md").read_text() == _NEW_SKILL
    assert br._classify_review_result([lock_line, created]) == "skill"


def test_a_lesson_saved_nowhere_still_shows_the_refused_change(home):
    locked = home / "skills/git-commit-style/SKILL.md"
    before = locked.read_text()
    [line] = br.summarize_background_review_actions(_review(_patch("git-commit-style")), [])
    assert "'git-commit-style'" in line and "change not applied" in line
    assert _LESSON in line
    assert _RULE not in line  # the patch's unchanged context is not the lesson
    assert locked.read_text() == before


def test_a_write_staged_for_approval_does_not_count_as_saved(home):
    staged = {"role": "tool", "tool_call_id": "call_2", "content": json.dumps(
        {"success": True, "staged": True, "message": "Waiting for approval."})}
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_2", "type": "function", "function": {
        "name": "skill_manage", "arguments": json.dumps(_create())}}]}
    [line] = br.summarize_background_review_actions(_review(_patch("git-commit-style")) + [call, staged], [])
    assert "change not applied" in line and _LESSON in line


def test_a_refused_batch_says_nothing_was_applied_and_the_resent_ops_are_reported(home):
    free = home / "skills/my-conventions/SKILL.md"
    before = free.read_text()
    sibling = _patch("my-conventions", _RULE + "\nBranch rule.")
    batch = _review({"operations": [sibling, _patch("git-commit-style")]})
    refusal = json.loads(batch[1]["content"])
    assert refusal["failed_index"] == 1 and "Nothing in this batch was applied" in refusal["error"]
    assert free.read_text() == before  # the batch rolled the unlocked write back

    [line] = br.summarize_background_review_actions(batch, [])
    assert "'git-commit-style'" in line and _LESSON in line
    assert "nor were 1 other change(s)" in line and "Branch rule." not in line

    # The review resends the sibling and moves the lesson to a new skill, in the real (batch) shape.
    resent = batch + _review({"operations": [sibling, _create()]}, "call_2")
    lock_line, patched, created = br.summarize_background_review_actions(resent, [])
    assert "Branch rule." in free.read_text()
    assert "lesson saved in 'commit-ticket-conventions' instead" in lock_line
    assert "'my-conventions'" not in lock_line  # the resent sibling is not where the lesson went
    assert "my-conventions" in patched and "commit-ticket-conventions" in created


def test_resending_only_the_sibling_does_not_pass_for_saving_the_lesson(home):
    sibling = _patch("my-conventions", _RULE + "\nBranch rule.")
    messages = (_review({"operations": [sibling, _patch("git-commit-style")]})
                + _review({"operations": [sibling]}, "call_2"))
    lock_line, patched = br.summarize_background_review_actions(messages, [])
    assert "change not applied" in lock_line and _LESSON in lock_line
    assert "my-conventions" in patched


def test_a_sibling_named_by_the_call_is_not_credited_either(home):
    unnamed = {k: v for k, v in _patch("my-conventions", _RULE + "\nBranch rule.").items() if k != "name"}
    batch = {"name": "my-conventions", "operations": [unnamed, _patch("git-commit-style")]}
    messages = _review(batch) + _review({"operations": [_patch("my-conventions", _RULE + "\nBranch rule.")]}, "call_2")
    assert json.loads(messages[1]["content"])["_locked"] is True
    assert "change not applied" in br.summarize_background_review_actions(messages, [])[0]


def test_a_later_refusal_of_the_same_skill_adds_its_siblings(home):
    sibling = _patch("my-conventions", _RULE + "\nBranch rule.")
    messages = (_review(_patch("git-commit-style"))
                + _review({"operations": [sibling, _patch("git-commit-style")]}, "call_2")
                + _review({"operations": [sibling]}, "call_3"))
    lock_line, patched = br.summarize_background_review_actions(messages, [])
    assert "change not applied" in lock_line and "my-conventions" in patched


def test_a_removed_file_is_not_where_the_lesson_went(home):
    write = {"action": "write_file", "name": "my-conventions", "file_path": "references/old.md", "file_content": "x\n"}
    remove = {"action": "remove_file", "name": "my-conventions", "file_path": "references/old.md"}
    messages = _review(write, "call_0") + _review(_patch("git-commit-style")) + _review(remove, "call_2")
    assert json.loads(messages[-1]["content"])["success"] is True
    lock_line = br.summarize_background_review_actions(messages, [])[1]
    assert "change not applied" in lock_line


def test_a_skill_the_session_loaded_is_named_only_when_nothing_else_was_written(home):
    viewed = [{"role": "assistant", "content": "", "tool_calls": [{"id": "v1", "type": "function", "function": {
        "name": "skill_view", "arguments": json.dumps({"name": "my-conventions"})}}]}]
    own_lesson = _patch("my-conventions", _RULE + "\nBranch rule.")
    refusal = _review(_patch("git-commit-style"))
    both = refusal + _review(own_lesson, "call_2") + _review(_create(), "call_3")
    assert "in 'commit-ticket-conventions' instead" in br.summarize_background_review_actions(both, viewed)[0]

    only_loaded = refusal + _review({**own_lesson, "new_string": _RULE + "\n" + _LESSON}, "call_4")
    assert "in 'my-conventions' instead" in br.summarize_background_review_actions(only_loaded, viewed)[0]


def test_a_one_op_batch_refusal_names_the_skill_and_the_lesson(home):
    [line] = br.summarize_background_review_actions(_review({"operations": [_patch("git-commit-style")]}), [])
    assert "'git-commit-style'" in line and _LESSON in line and "other change" not in line


def test_a_retried_refusal_is_reported_once(home):
    messages = _review(_patch("git-commit-style")) + _review(_patch("git-commit-style"), "call_2")
    assert len(br.summarize_background_review_actions(messages, [])) == 1


def test_a_retry_resent_in_a_batch_still_says_its_other_changes_were_not_applied(home):
    sibling = _patch("my-conventions", _RULE + "\nBranch rule.")
    messages = (_review(_patch("git-commit-style"))
                + _review({"operations": [sibling, _patch("git-commit-style")]}, "call_2"))
    [line] = br.summarize_background_review_actions(messages, [])
    assert _LESSON in line and "nor were 1 other change(s)" in line


def test_a_different_lesson_refused_later_is_not_folded_into_the_first(home):
    first, second = _patch("git-commit-style"), _patch("git-commit-style", _RULE + "\nSign every commit.")
    messages = _review(first) + _review(_create(), "call_2") + _review(second, "call_3")
    saved, _, unsaved = br.summarize_background_review_actions(messages, [])
    assert "lesson saved in 'commit-ticket-conventions'" in saved
    assert "change not applied" in unsaved and "Sign every commit." in unsaved


def test_lessons_that_differ_past_the_shown_preview_stay_apart(home):
    long = _RULE + "\n" + "Keep the subject short. " * 30
    messages = (_review(_patch("git-commit-style", long + "Sign every commit."))
                + _review(_patch("git-commit-style", long + "Squash fixups."), "call_2"))
    assert len(br.summarize_background_review_actions(messages, [])) == 2


def test_a_write_before_the_refusal_is_not_where_the_lesson_went(home):
    messages = _review(_create(), "call_0") + _review(_patch("git-commit-style"))
    created, lock_line = br.summarize_background_review_actions(messages, [])
    assert "created" in created and "change not applied" in lock_line


@pytest.mark.parametrize("mode, shown", [("on", True), ("verbose", True), ("off", False)])
def test_the_line_follows_the_review_notification_setting(home, mode, shown):
    messages = _review(_patch("git-commit-style"))
    actions = br.summarize_background_review_actions(messages, [], notification_mode=mode)
    assert bool(actions) is shown


def test_other_refusals_stay_out_of_the_summary(home):
    wrong = _review({**_patch("my-conventions"), "old_string": "text that is not there"})
    assert json.loads(wrong[1]["content"])["success"] is False
    assert br.summarize_background_review_actions(wrong, []) == []


def test_a_refusal_already_in_the_conversation_is_not_reported_again(home):
    messages = _review(_patch("git-commit-style"))
    assert br.summarize_background_review_actions(messages, prior_snapshot=messages) == []


@pytest.mark.parametrize("arguments", ["{not json", "null", "[]"])
def test_unreadable_call_arguments_still_report_the_refusal(home, arguments):
    messages = _review(_patch("git-commit-style")) + _review(_create(), "call_2")
    messages[0]["tool_calls"][0]["function"]["arguments"] = arguments
    lock_line, created = br.summarize_background_review_actions(messages, [])
    assert "lock" in lock_line and "commit-ticket-conventions" in created
    [alone] = br.summarize_background_review_actions(messages[:2], [])
    assert "change not applied" in alone and alone.endswith("…")


def test_a_lock_only_review_is_not_counted_as_a_skill_write(home):
    actions = br.summarize_background_review_actions(_review(_patch("git-commit-style")), [])
    assert br._classify_review_result(actions) == "none"


def test_the_review_refusal_points_to_the_next_steps_and_the_foreground_one_is_unchanged(home):
    from tools.skill_lock import skill_refusal
    from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin
    foreground = json.loads(_review(_patch("git-commit-style"))[1]["content"])["error"]
    assert skill_refusal("git-commit-style") in foreground

    token = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        review = json.loads(_review(_patch("git-commit-style"))[1]["content"])
    finally:
        reset_current_write_origin(token)
    assert review["_locked"] is True
    assert "tell the user" not in review["error"]
    assert "does not fit" in review["error"] and "new class-level skill" in review["error"]
    assert "don't copy" in review["error"] and "hermes curator unlock git-commit-style" in review["error"]


@pytest.mark.parametrize("name", ["_SKILL_REVIEW_PROMPT", "_COMBINED_REVIEW_PROMPT"])
def test_skill_prompts_continue_the_preference_order_past_a_locked_skill(name):
    prompt = getattr(br, name)
    assert br._LOCKED_SKILL_RULE in prompt
    assert "in your summary instead" not in prompt
    assert "does not fit and go on with steps 2, 3 and 4 below in that order" in prompt
    assert "new class-level skill" in prompt and "never copy" in prompt
    assert prompt.index(br._LOCKED_SKILL_RULE) < prompt.index("  2. UPDATE AN EXISTING UMBRELLA")
    assert "Nothing to save." in prompt  # nothing learned still means nothing written


def test_memory_only_prompt_says_nothing_about_skill_locks():
    assert "LOCKED" not in br._MEMORY_REVIEW_PROMPT
