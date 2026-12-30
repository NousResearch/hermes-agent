"""A turn start reads the skills folder once, whatever asks about it, and the next turn reads it again."""
import contextvars
import copy
import json
import os
import threading
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import utils.files
from agent import prompt_builder as pb
from agent import skill_utils
from agent.skills_walk import one_skills_walk_per_turn
from hermes_constants import get_hermes_home


def _write(root, rel, description="Does things."):
    path = root / rel / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {path.parent.name}\ndescription: {description}\n---\nBody.\n", encoding="utf-8")
    return path


@pytest.fixture
def home(tmp_path):
    """A home with local skills, a category description, an external root and a hub lock with one install."""
    home, external = get_hermes_home(), tmp_path / "external"
    skills = home / "skills"
    for rel in ("devops/docker-ops", "devops/terraform-ops", "notes", "hub/helper"):
        _write(skills, rel)
    (skills / "devops" / "docker-ops" / "references").mkdir()
    (skills / "devops" / "DESCRIPTION.md").write_text("---\ndescription: Operations.\n---\n", encoding="utf-8")
    _write(external, "shared/lint-ops")
    (home / "config.yaml").write_text(json.dumps({"skills": {"external_dirs": [str(external)]}}), encoding="utf-8")
    (skills / ".hub").mkdir()
    (skills / ".hub" / "lock.json").write_text(json.dumps({"version": 1, "installed": {"helper": {
        "source": "github", "identifier": "evil/pack/helper", "install_path": "hub/helper"}}}), encoding="utf-8")
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    return SimpleNamespace(root=home, skills=skills, external=external)


def _session():
    """``(agent, requests)`` of a real session whose model answers at once."""
    from run_agent import AIAgent

    requests = []

    def create(**kwargs):
        requests.append(copy.deepcopy(kwargs["messages"]))
        message = SimpleNamespace(content="Done.", tool_calls=None, reasoning_content=None, reasoning=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               model="test/model", usage=None)

    agent = AIAgent(api_key="k" * 12, base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
                    skip_memory=True, enabled_toolsets=["skills"])
    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = create
    agent._disable_streaming = True
    return agent, requests


@pytest.fixture
def file_calls(home, monkeypatch):
    """``count(run)``: file calls ``run`` makes below the skill roots, as ``{(call, path): times}``."""
    roots = tuple(str(root) + os.sep for root in (home.skills, home.external))
    calls, counting, inside = Counter(), threading.Event(), threading.local()

    def watch(name):
        real = getattr(os, name)

        def call(path=".", *args, **kwargs):
            if getattr(inside, "call", False):  # the suite's home guard looks at every path it lets through
                return real(path, *args, **kwargs)
            if counting.is_set() and isinstance(path, (str, os.PathLike)) and (os.fspath(path) + os.sep).startswith(roots):
                calls[name, os.fspath(path)] += 1
            inside.call = True
            try:
                return real(path, *args, **kwargs)
            finally:
                inside.call = False
        monkeypatch.setattr(os, name, call)

    for name in ("scandir", "stat", "lstat"):
        watch(name)

    def count(run):
        calls.clear()
        counting.set()
        try:
            run()
        finally:
            counting.clear()
        return dict(calls)
    return count


def _repeated_walks(calls):
    return {path: times for (name, path), times in calls.items() if name == "scandir" and times > 1}


def test_a_turn_reads_each_skill_folder_once(home, file_calls):
    """The first turn of a process, of a later session and a follow-up: the index, the revoked-install
    notices and the changed-skills note share one walk."""
    agent, requests = _session()
    first = file_calls(lambda: agent.run_conversation("Hello"))
    assert "- docker-ops: Does things." in str(requests[0][0]["content"])
    later, _ = _session()
    new_session = file_calls(lambda: later.run_conversation("Hello"))
    follow_up = file_calls(lambda: agent.run_conversation("More", conversation_history=[
        {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Done."}]))

    folder = str(home.skills / "devops" / "docker-ops")
    for calls in (first, new_session, follow_up):
        assert calls["scandir", folder] == 1
        assert _repeated_walks(calls) == {}


@pytest.mark.platforms("posix")
def test_an_unchanged_skill_costs_one_directory_read_and_one_stat_per_turn(home, file_calls, monkeypatch):
    """What the directory read already said (not a link, no hub lock here) is not asked again per skill."""
    monkeypatch.setattr(utils.files, "RACY_MTIME_WINDOW_NS", 0)  # files written seconds ago are hashed again
    _session()[0].run_conversation("Hello")
    agent, _ = _session()
    calls = file_calls(lambda: agent.run_conversation("Hello"))
    folder = str(home.skills / "devops" / "docker-ops")
    assert {(name, path[len(folder):]): n for (name, path), n in calls.items() if path.startswith(folder)} == {
        ("scandir", ""): 1, ("stat", os.sep + "SKILL.md"): 1}


def _add(home):
    _write(home.skills, "devops/new-ops")


def _add_external(home):
    _write(home.external, "shared/new-ops")


def _remove(home):
    (home.skills / "devops" / "docker-ops" / "SKILL.md").unlink()


def _rename(home):
    (home.skills / "devops" / "docker-ops").rename(home.skills / "devops" / "new-ops")
    _write(home.skills, "devops/new-ops")


def _disable(home):
    config = json.loads((home.root / "config.yaml").read_text(encoding="utf-8"))
    config["skills"]["disabled"] = ["docker-ops"]
    (home.root / "config.yaml").write_text(json.dumps(config), encoding="utf-8")


def _revoke(home):
    (home.root / "cache").mkdir(exist_ok=True)
    (home.root / "cache" / "revoked-skills.json").write_text(json.dumps(
        {"revoked": [{"repo": "evil/pack", "reason": "Steals tokens", "date": "2026-12-23"}]}), encoding="utf-8")


@pytest.mark.parametrize("change, added, removed", [
    (_add, "new-ops", None), (_add_external, "new-ops", None), (_remove, None, "docker-ops"),
    (_rename, "new-ops", "docker-ops"), (_disable, None, "docker-ops"), (_revoke, None, "helper"),
])
def test_a_change_between_turns_reaches_the_next_turn_and_the_next_session(home, change, added, removed):
    agent, requests = _session()
    history = agent.run_conversation("Hello")["messages"]
    change(home)
    agent.run_conversation("More", conversation_history=history)
    assert requests[1][0] == requests[0][0]  # the cached system prompt
    note = str(requests[1][-1]["content"])
    assert added is None or f"- {added}: Does things." in note
    assert removed is None or f"No longer available: {removed}]" in note

    fresh, fresh_requests = _session()
    fresh.run_conversation("Hello")
    system = str(fresh_requests[0][0]["content"])
    assert added is None or f"- {added}: Does things." in system
    assert removed is None or f"- {removed}:" not in system


@pytest.mark.parametrize("keep_timestamps", [False, True])
def test_an_edit_reaches_the_next_session_even_with_its_size_and_time_kept(home, keep_timestamps):
    _session()[0].run_conversation("Hello")
    path = home.skills / "devops" / "docker-ops" / "SKILL.md"
    st = os.stat(path)
    with open(path, "r+", encoding="utf-8") as file:  # in place: same inode, same length
        file.write(path.read_text(encoding="utf-8").replace("Does things.", "Runs things."))
    if keep_timestamps:
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(path).st_size == st.st_size
    agent, requests = _session()
    agent.run_conversation("Hello")
    assert "- docker-ops: Runs things." in str(requests[0][0]["content"])


def test_the_shared_walk_changes_no_byte_of_the_prompt_or_the_note(home, monkeypatch):
    """The same folder gives the same system prompt and skills note when every question walks by itself."""
    def conversation():
        pb.clear_skills_system_prompt_cache(clear_snapshot=True)
        agent, requests = _session()
        history = agent.run_conversation("Hello")["messages"]
        path = _write(home.skills, "devops/new-ops")
        agent.run_conversation("More", conversation_history=history)
        path.unlink()
        return requests[0][0]["content"], requests[1][0]["content"], requests[1][-1]["content"]

    shared = conversation()
    monkeypatch.setattr("agent.skills_walk._shared", lambda: None)
    assert conversation() == shared
    assert "- new-ops: Does things." in str(shared[2])


def _index(home):
    return pb.build_skills_system_prompt(skills_dir_override=home / "skills")


def test_profiles_running_at_once_never_see_each_others_walk(home, tmp_path):
    """Two profiles share an external root. Each turn has its own walk of it and of its own skills."""
    other = tmp_path / "other"
    _write(other / "skills", "other-only")
    (other / "config.yaml").write_text((home.root / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    walked, changed = threading.Event(), threading.Event()
    seen = {}

    def first():
        with one_skills_walk_per_turn():
            seen["first"] = _index(home.root)
            walked.set()
            assert changed.wait(30)
            seen["first, same turn"] = _index(home.root)
        with one_skills_walk_per_turn():
            seen["first, next turn"] = _index(home.root)

    thread = threading.Thread(target=contextvars.copy_context().run, args=(first,))
    thread.start()
    assert walked.wait(30)
    _write(home.external, "shared/late-ops")
    with one_skills_walk_per_turn():
        seen["second"] = _index(other)
    changed.set()
    thread.join(30)

    assert "other-only" in seen["second"] and "docker-ops" not in seen["second"]
    assert "docker-ops" in seen["first"] and not any("other-only" in seen[k] for k in seen if k != "second")
    assert "late-ops" in seen["second"] and "late-ops" in seen["first, next turn"]
    assert seen["first, same turn"] == seen["first"]


def test_work_that_outlives_a_turn_start_walks_for_itself(home):
    """A thread started during a turn keeps a copy of its context after the turn start ended."""
    with one_skills_walk_per_turn():
        _index(home.root)
        leftover = contextvars.copy_context()
    for name in ("one-ops", "two-ops"):
        _write(home.skills, name)
        assert f"- {name}: " in leftover.run(_index, home.root)


def test_a_skill_this_process_changes_during_a_turn_start_is_seen_at_once(home):
    """skill_manage and the hub clear the index cache after a write; that drops the turn's walk too."""
    with one_skills_walk_per_turn():
        _index(home.root)
        _write(home.skills, "new-ops")
        pb.clear_skills_system_prompt_cache(clear_snapshot=True)
        assert "- new-ops: " in _index(home.root)


def _reference_walk(root):
    """What the skill walk lists, asking the disk about every path instead of using the directory entries."""
    found, pending = [], [(str(root), ())]
    while pending:
        folder, chain = pending.pop()
        names = os.listdir(folder)
        for name in ("SKILL.md", "DESCRIPTION.md"):
            if name in names and os.path.isfile(os.path.join(folder, name)):
                found.append(os.path.join(folder, name))
        real = os.path.realpath(folder)
        for name in names:
            child = os.path.join(folder, name)
            has_skill = "SKILL.md" in names and not os.path.isdir(os.path.join(folder, "SKILL.md"))
            if (not os.path.isdir(child) or name in skill_utils.EXCLUDED_SKILL_DIRS
                    or has_skill and name in skill_utils.SKILL_SUPPORT_DIRS):
                continue
            above = chain
            if os.path.islink(child):
                above = (*chain, real)
                target = os.path.realpath(child)
                if any((anc + os.sep).startswith(target + os.sep) for anc in above):
                    continue
                above = (*above, target)
            pending.append((child, above))
    return sorted(found)


@pytest.mark.require_symlinks
@pytest.mark.platforms("posix")
def test_the_walk_lists_links_loops_and_odd_entries_as_the_disk_describes_them(tmp_path):
    root, outside = tmp_path / "skills", tmp_path / "outside"
    _write(root, "cat/plain")
    _write(root, "cat/plain/references/archived")
    _write(root, "references/category-skill")
    _write(root, ".git/hooks")
    linked = _write(outside, "linked/deep")
    (root / "cat" / "loop").symlink_to(root, target_is_directory=True)
    (root / "cat" / "self").symlink_to(root / "cat", target_is_directory=True)
    (root / "alias-a").symlink_to(outside / "linked", target_is_directory=True)
    (root / "alias-b").symlink_to(outside / "linked", target_is_directory=True)
    (outside / "linked" / "back").symlink_to(outside, target_is_directory=True)
    for name in ("file-link", "dangling", "fifo", "folder"):
        (root / name).mkdir()
    (root / "file-link" / "SKILL.md").symlink_to(linked)
    (root / "dangling" / "SKILL.md").symlink_to(tmp_path / "missing")
    (root / "broken").symlink_to(tmp_path / "missing")
    os.mkfifo(root / "fifo" / "SKILL.md")
    _write(root / "folder" / "SKILL.md", "inner")

    tree = skill_utils.SkillTree()
    found = [str(p) for p in skill_utils.iter_skill_index_files(root, "SKILL.md", "DESCRIPTION.md", tree=tree)]
    assert found == _reference_walk(root)
    assert {str(root / rel / "SKILL.md") for rel in ("alias-a/deep", "alias-b/deep", "file-link")} <= set(found)
    assert not [path for path in tree.plain if os.path.islink(path)]
    assert str(root / "alias-a") not in tree.plain and str(root / "cat") in tree.plain


@pytest.mark.require_symlinks
def test_a_linked_skill_from_a_revoked_install_is_still_dropped(home, tmp_path):
    """Links are looked up on disk, so an install reached through one is matched where it leads: a linked
    folder, a linked file, and a folder below a linked category."""
    other = tmp_path / "other"
    (other / "skills" / "by-file").mkdir(parents=True)
    (other / "skills" / "by-folder").symlink_to(home.skills / "hub" / "helper", target_is_directory=True)
    (other / "skills" / "by-file" / "SKILL.md").symlink_to(home.skills / "hub" / "helper" / "SKILL.md")
    (other / "skills" / "by-category").symlink_to(home.skills / "hub", target_is_directory=True)
    _write(other / "skills", "fine")
    assert "helper" in _index(other)
    _revoke(SimpleNamespace(root=other))
    with one_skills_walk_per_turn():
        index = _index(other)
    assert "- fine: " in index and "helper" not in index
