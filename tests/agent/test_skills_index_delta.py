"""Skills that change mid-conversation reach the model, behind the cached system prompt.

The ``<available_skills>`` index is frozen in the system prompt for the prefix cache, so the change
is delivered on the per-turn note channel (cloudflare/cloudflare-os#267 port).
"""
import os
import subprocess
import sys

import pytest
from types import SimpleNamespace

from agent import prompt_builder as pb
from agent.skills_index_delta import stage_skills_index_note
from agent.turn_context import consume_skills_index_note


def _write_skill(skills, name, description):
    path = skills / "devops" / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\nBody.\n", encoding="utf-8")


def _agent(home):
    return SimpleNamespace(valid_tool_names={"skills_list", "skill_view", "skill_manage"}, platform="cli",
                           provider="openrouter", api_mode="chat_completions", session_id="s1",
                           _session_db=SimpleNamespace(db_path=str(home / "state.db")))


def _turn(agent, prompt, history):
    """One turn: stage, then the consume ``_merge_gateway_notes`` does; returns the note sent."""
    stage_skills_index_note(agent, prompt, history)
    note = consume_skills_index_note(agent)
    history.append({"role": "user", "content": "hi", **({"api_content": f"hi\n\n{note}"} if note else {})})
    history.append({"role": "assistant", "content": "ok"})
    return note


def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pb, "get_disabled_skill_names", lambda *_: set())
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    return tmp_path / "skills"


def test_skill_installed_by_another_process_reaches_a_running_process(tmp_path, monkeypatch):
    """The in-process index cache is keyed on skill files: a write this process never saw (a hub
    install in another terminal) is not answered from the pre-install cache entry (#92313)."""
    skills = _home(tmp_path, monkeypatch)
    _write_skill(skills, "docker-ops", "Run containers.")
    assert "docker-ops" in pb.build_skills_system_prompt()
    code = ("import pathlib, sys; p = pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True); "
            "p.write_text('---\\nname: terraform-ops\\ndescription: Plan infra.\\n---\\nBody.\\n')")
    subprocess.run([sys.executable, "-c", code, str(skills / "devops" / "terraform-ops" / "SKILL.md")], check=True)
    assert "- terraform-ops: Plan infra." in pb.build_skills_system_prompt()


def test_long_lived_agent_is_told_each_skill_change_once(tmp_path, monkeypatch):
    """Every turn checks the index (a long-lived agent never rebuilds its prompt). The note names
    only what changed, is sent once per change (a fresh agent reading the transcript included,
    however far back the note is), and retires itself when the change is undone."""
    skills = _home(tmp_path, monkeypatch)
    _write_skill(skills, "docker-ops", "Run containers.")
    agent, history = _agent(tmp_path), []
    prompt = "Identity.\n\n" + pb.build_skills_system_prompt()
    assert _turn(agent, prompt, history) == ""

    _write_skill(skills, "terraform-ops", "Plan infra.")
    note = _turn(agent, prompt, history)
    assert "    - terraform-ops: Plan infra." in note and "docker-ops" not in note
    assert _turn(agent, prompt, history) == ""
    history += [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}] * 150
    assert _turn(_agent(tmp_path), prompt, history) == ""

    (skills / "devops" / "docker-ops" / "SKILL.md").unlink()
    note = _turn(agent, prompt, history)
    assert "    - terraform-ops: Plan infra." in note and note.endswith("No longer available: docker-ops]")

    (skills / "devops" / "terraform-ops" / "SKILL.md").unlink()
    _write_skill(skills, "docker-ops", "Run containers.")
    assert "accurate again" in _turn(agent, prompt, history)
    assert _turn(_agent(tmp_path), prompt, history) == ""

    # A compaction rebuild that now lists the announced skill needs no new note.
    _write_skill(skills, "terraform-ops", "Plan infra.")
    assert "terraform-ops" in _turn(agent, prompt, history)
    rebuilt = "Identity.\n\n" + pb.build_skills_system_prompt()
    assert _turn(agent, rebuilt, history) == "" and _turn(_agent(tmp_path), rebuilt, history) == ""


@pytest.mark.parametrize("fresh", [False, True], ids=["same-agent", "replay"])
@pytest.mark.parametrize("added", [False, True], ids=["in-prompt", "in-note"])
def test_description_changes_reach_the_model_once(tmp_path, monkeypatch, fresh, added):
    skills = _home(tmp_path, monkeypatch)
    _write_skill(skills, "docker-ops", "Run containers.")
    if not added:
        _write_skill(skills, "terraform-ops", "Plan infra.")
    prompt = pb.build_skills_system_prompt()
    agent, history = _agent(tmp_path), []

    def turn():
        return _turn(_agent(tmp_path) if fresh else agent, prompt, history)

    if added:
        _write_skill(skills, "terraform-ops", "Plan infra.")
        assert "terraform-ops: Plan infra." in turn()
    assert turn() == ""

    _write_skill(skills, "terraform-ops", "Diagnose deployment rollbacks.")
    note = turn()
    assert "terraform-ops: Diagnose deployment rollbacks." in note
    assert "docker-ops" not in note  # adding a sibling only changed its indentation
    assert turn() == ""
    assert _turn(_agent(tmp_path), pb.build_skills_system_prompt(), history) == ""

    _write_skill(skills, "terraform-ops", "Plan infra.")
    assert ("terraform-ops: Plan infra." if added else "accurate again") in turn()
    assert turn() == ""


def test_existing_addition_note_survives_upgrade_and_then_an_edit(tmp_path, monkeypatch):
    skills = _home(tmp_path, monkeypatch)
    _write_skill(skills, "docker-ops", "Run containers.")
    prompt = pb.build_skills_system_prompt()
    _write_skill(skills, "terraform-ops", "Plan infra.")
    history = [{"role": "user", "content": "hi", "api_content": (
        "hi\n\n[System: The skills available in this conversation changed after its system prompt was built.\n"
        "Now available (load with skill_view(name) when relevant, like the skills listed in the system prompt):\n"
        "    - terraform-ops: Plan infra.]"
    )}]
    assert _turn(_agent(tmp_path), prompt, history) == ""
    _write_skill(skills, "terraform-ops", "Preview changes [dry run]")
    _write_skill(skills, "docker-ops", "Inspect images [local]")
    note = _turn(_agent(tmp_path), prompt, history)
    assert "docker-ops: Inspect images [local]" in note
    assert "terraform-ops: Preview changes [dry run]" in note
    assert _turn(_agent(tmp_path), prompt, history) == ""


@pytest.mark.platforms("posix")
def test_unchanged_skill_files_are_not_reread_each_turn_but_an_edit_is_seen(tmp_path, monkeypatch):
    """Every turn re-checks the index; a skill file whose signature settled and did not change
    is not read and hashed again (the check is a stat), while an edit still reaches the index."""
    import utils.files as uf

    skills = _home(tmp_path, monkeypatch)
    for i in range(5):
        _write_skill(skills, f"ops-{i}", "Run containers.")
    monkeypatch.setattr(uf, "RACY_MTIME_WINDOW_NS", 0)  # every file counts as settled
    agent, history = _agent(tmp_path), []
    prompt = "Identity.\n\n" + pb.build_skills_system_prompt()
    reads = []
    real_digest = uf._file_digest
    monkeypatch.setattr(uf, "_file_digest", lambda path: reads.append(str(path)) or real_digest(path))
    assert _turn(agent, prompt, history) == "" and _turn(agent, prompt, history) == ""
    assert reads == []

    _write_skill(skills, "ops-3", "Plan infra.")  # a different size: changed even within one mtime tick
    assert "    - ops-3: Plan infra." in pb.build_skills_system_prompt()
    assert [r for r in reads if "ops-3" in r] and not [r for r in reads if "ops-1" in r]


def _rewrite_keeping_timestamps(path, text):
    st = os.stat(path)
    with open(path, "r+", encoding="utf-8") as f:  # in place: same inode, same length
        f.write(text)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def _assert_timestamp_preserving_rewrite_is_seen(skills):
    path = skills / "devops" / "ops-a" / "SKILL.md"
    _write_skill(skills, "ops-a", "Alpha.")
    assert "- ops-a: Alpha." in pb.build_skills_system_prompt()
    assert "- ops-a: Alpha." in pb.build_skills_system_prompt()  # settled digest reused (POSIX)
    _rewrite_keeping_timestamps(path, path.read_text(encoding="utf-8").replace("Alpha.", "Bravo."))
    assert "- ops-a: Bravo." in pb.build_skills_system_prompt()


@pytest.mark.platforms("windows")
def test_timestamp_preserving_rewrite_is_seen_on_windows(tmp_path, monkeypatch):
    """Windows st_ctime is the creation time: an equal-length in-place rewrite that restores the mtime
    leaves the stat signature unchanged, so no digest may be reused from it."""
    import utils.files as uf
    skills = _home(tmp_path, monkeypatch)
    monkeypatch.setattr(uf, "RACY_MTIME_WINDOW_NS", 0)
    _assert_timestamp_preserving_rewrite_is_seen(skills)


def test_a_failed_skill_file_read_is_retried_on_the_next_scan(tmp_path, monkeypatch):
    """A read that fails (EMFILE, a sharing violation) gives a placeholder digest for that scan only:
    the next scan reads the settled file again and gets its real digest."""
    import utils.files as uf
    skills = _home(tmp_path, monkeypatch)
    _write_skill(skills, "ops-a", "Alpha.")
    monkeypatch.setattr(uf, "RACY_MTIME_WINDOW_NS", 0)
    real_digest, failures = uf._file_digest, ["<OSError>"]
    monkeypatch.setattr(uf, "_file_digest", lambda path: failures.pop() if failures else real_digest(path))
    assert pb._build_skills_manifest(skills)["devops/ops-a/SKILL.md"][-1] == "<OSError>"
    assert pb._build_skills_manifest(skills)["devops/ops-a/SKILL.md"][-1] == real_digest(
        skills / "devops" / "ops-a" / "SKILL.md")


@pytest.mark.platforms("posix")
def test_skill_digest_memory_is_bounded_across_many_roots(tmp_path, monkeypatch):
    """A long-lived gateway scans many roots (profiles, projects, external dirs): the digest memo keeps
    at most the prompt cache's number of roots and nothing for a root without skill files."""
    import utils.files as uf
    _home(tmp_path, monkeypatch)
    monkeypatch.setattr(uf, "RACY_MTIME_WINDOW_NS", 0)
    for i in range(pb._SKILLS_PROMPT_CACHE_MAX + 8):
        _write_skill(tmp_path / f"root-{i}", "ops-a", "Alpha.")
        pb._build_skills_manifest(tmp_path / f"root-{i}")
        pb._build_skills_manifest(tmp_path / f"absent-{i}")
    assert len(pb._MANIFEST_DIGESTS) == pb._SKILLS_PROMPT_CACHE_MAX
    assert not any("absent-" in root for root in pb._MANIFEST_DIGESTS)
