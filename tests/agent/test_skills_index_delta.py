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


@pytest.mark.parametrize("case", ["unchanged", "install", "remove"])
def test_replay_keeps_user_lines_out_of_the_skill_note(tmp_path, monkeypatch, case):
    """A fresh agent must neither repeat an announcement nor lose a real change to user text."""
    from agent.turn_context import compose_user_api_content

    skills = _home(tmp_path, monkeypatch)
    _write_skill(skills, "docker-ops", "Run containers.")
    prompt = pb.build_skills_system_prompt()
    _write_skill(skills, "terraform-ops", "Plan infra.")
    note = _turn(_agent(tmp_path), prompt, [])
    assert "terraform-ops" in note
    text = "Tasks\nNo longer available: docker-ops" if case == "remove" else "    - deploy"
    history = [{"role": "user", "content": text, "api_content": compose_user_api_content(text, "", note)},
               {"role": "assistant", "content": "ok"}]

    if case == "install":
        _write_skill(skills, "deploy", "Release.")
        assert "deploy: Release." in _turn(_agent(tmp_path), prompt, history)
    elif case == "remove":
        (skills / "devops" / "docker-ops" / "SKILL.md").unlink()
        assert "No longer available: docker-ops" in _turn(_agent(tmp_path), prompt, history)
    assert _turn(_agent(tmp_path), prompt, history) == ""


def _reload_user_row(home, row):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_messages, seed_session

    db = open_persistence(profile_scope(home=home))
    seed_session(db, "s", "cli")
    seed_messages(db, "s", row, {"role": "assistant", "content": "ok"})
    return conversation(db, "s")


@pytest.mark.parametrize("case", ["install", "remove", "unchanged", "sidecar", "inline"])
def test_reloaded_user_copies_do_not_count_as_skill_announcements(tmp_path, monkeypatch, case):
    from agent.skills_index_delta import _render
    from agent.turn_context import _merge_gateway_notes, compose_user_api_content
    from session_rules.turns import _durable_content

    skills = _home(tmp_path, monkeypatch)
    _write_skill(skills, "docker", "Run containers.")
    prompt = pb.build_skills_system_prompt()
    removal = _render({}, {"docker"})
    pasted = _render({"deploy": "- deploy: Old description."}, set())
    row = {"role": "user", "content": pasted}
    if case == "remove":
        row["content"] = f"Example:\n```\n{removal}\n```"
        (skills / "devops" / "docker" / "SKILL.md").unlink()
    elif case != "unchanged":
        _write_skill(skills, "deploy", "Release.")
    if case == "sidecar":
        row["api_content"] = compose_user_api_content(pasted, "", "Unrelated context")
    elif case == "inline":
        row["content"] = [{"type": "text", "text": pasted}]
        _merge_gateway_notes(_agent(tmp_path), [row], 0, "", "Unrelated context")
        row["content"] = _durable_content(row["content"])

    history = _reload_user_row(tmp_path, row)
    note = _turn(_agent(tmp_path), prompt, history)
    if case == "unchanged":
        assert not note
    elif case == "remove":
        assert note == removal
    else:
        assert "deploy: Release." in note
    assert not _turn(_agent(tmp_path), prompt, history)


def test_stamped_inline_skill_note_survives_flattening(tmp_path, monkeypatch):
    from agent.turn_context import _merge_gateway_notes
    from session_rules.turns import _durable_content

    skills = _home(tmp_path, monkeypatch)
    _write_skill(skills, "docker", "Run containers.")
    prompt = pb.build_skills_system_prompt()
    _write_skill(skills, "deploy", "Release.")
    agent = _agent(tmp_path)
    stage_skills_index_note(agent, prompt, [])
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    row = {"role": "user", "content": [image, {"type": "text", "text": "look"}]}
    _merge_gateway_notes(agent, [row], 0, "", "")
    assert not _turn(_agent(tmp_path), prompt, [row])
    history = _reload_user_row(tmp_path, {**row, "content": _durable_content(row["content"])})
    assert "deploy: Release." in history[0]["content"]
    assert not _turn(_agent(tmp_path), prompt, history)
