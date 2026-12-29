"""Inbound ``@`` references stay inside the turn's own profile when it is confined (#157590).

A multiplexed secondary profile's messaging, A2A or managed (kanban, one-shot) turn may read only
its own store (the ``session_search`` rule); the same holds for ``@`` references expanded before
the model runs. A local (CLI/TUI/Desktop) session is the operator's own and keeps cross-profile reads.
"""
import json
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.context_references import preprocess_context_references
from agent.secret_scope import reset_multiplex_context, set_multiplex_context
from gateway import session_policy
from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_context_refs import managed_turn_text
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

MESSAGING = SessionSource(platform=Platform.WHATSAPP, chat_id="123")
LOCAL = SessionSource(platform=Platform.LOCAL, chat_id="local-chat")
A2A = SessionSource(platform=Platform.LOCAL, chat_id="a2a-chat")


@pytest.fixture
def homes(tmp_path, monkeypatch):
    # The workspace is the user's home, as for a gateway with no terminal.cwd: profiles sit inside it.
    root = tmp_path / ".hermes"
    (root / "profiles" / "alice" / "memories").mkdir(parents=True)
    (root / "profiles" / "bob").mkdir(parents=True)
    (root / "profiles" / "alice" / "memories" / "MEMORY.md").write_text("ALICE-SECRET\n")
    (root / "profiles" / "bob" / "notes.md").write_text("BOB-OWN\n")
    (root / "SOUL.md").write_text("DEFAULT-SOUL\n")
    (tmp_path / "todo.md").write_text("WORKSPACE-FILE\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    # Frozen launch policies: a Desktop chat, and a session an A2A peer's turns are forwarded into.
    policies = {"local-chat": SimpleNamespace(cwd=str(tmp_path), source="gui"),
                "a2a-chat": SimpleNamespace(cwd=str(tmp_path), source="a2a")}
    monkeypatch.setattr(session_policy, "policy_for_source", lambda runner, source: (
        policies.get(source.chat_id) if source.platform == Platform.LOCAL else None))
    return root


async def _context_length(_source, _session_key):
    return 200_000


async def _expand(homes, profile, ref, source=MESSAGING):
    """Expand ``ref`` (``@file:`` target, or a whole ``@`` reference) in a multiplexed turn bound to
    ``profile`` (bound and reset in this task's context)."""
    runner = object.__new__(GatewayRunner)
    runner._inbound_model_context_length = _context_length
    multiplex = set_multiplex_context(True)
    home = set_hermes_home_override(homes if profile == "default" else homes / "profiles" / profile)
    message = f"look {ref}" if ref.startswith("@") else f"look @file:{ref}"
    try:
        expanded = await runner._expand_inbound_context_references(source, "key", message)
    finally:
        reset_hermes_home_override(home)
        reset_multiplex_context(multiplex)
    assert expanded is not None
    return expanded


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [MESSAGING, A2A], ids=["messaging", "a2a-local-session"])
@pytest.mark.parametrize("ref, secret", [
    ("~/.hermes/profiles/alice/memories/MEMORY.md", "ALICE-SECRET"),
    ("~/.hermes/SOUL.md", "DEFAULT-SOUL"),
])
async def test_secondary_profile_turn_cannot_attach_another_profiles_files(homes, ref, secret, source):
    text = await _expand(homes, "bob", ref, source=source)
    assert secret not in text
    assert "another Hermes profile" in text


@pytest.mark.asyncio
async def test_secondary_profile_messaging_turn_still_attaches_its_own_files_and_workspace(homes):
    assert "BOB-OWN" in await _expand(homes, "bob", "~/.hermes/profiles/bob/notes.md")
    assert "WORKSPACE-FILE" in await _expand(homes, "bob", "todo.md")


@pytest.mark.asyncio
async def test_default_profile_messaging_turn_keeps_cross_profile_reads(homes):
    assert "ALICE-SECRET" in await _expand(homes, "default", "~/.hermes/profiles/alice/memories/MEMORY.md")


@pytest.mark.asyncio
async def test_local_session_on_a_secondary_profile_keeps_cross_profile_reads(homes):
    # Desktop stores large pastes under the root's composer-pastes, outside a secondary's home.
    assert "DEFAULT-SOUL" in await _expand(homes, "bob", "~/.hermes/SOUL.md", source=LOCAL)


@pytest.mark.asyncio
async def test_a_sibling_profile_linked_outside_the_root_stays_unreadable(homes, tmp_path):
    data = tmp_path / "alice-data"
    (homes / "profiles" / "alice").rename(data)
    (homes / "profiles" / "alice").symlink_to(data, target_is_directory=True)
    text = await _expand(homes, "bob", "alice-data/memories/MEMORY.md")
    assert "ALICE-SECRET" not in text and "another Hermes profile" in text


@pytest.mark.asyncio
async def test_a_bound_interactive_policy_does_not_lift_a_messaging_turns_confinement(homes, monkeypatch):
    monkeypatch.setattr(session_policy, "active_policy", lambda: SimpleNamespace(source="gui"))
    text = await _expand(homes, "bob", "~/.hermes/profiles/alice/memories/MEMORY.md")
    assert "ALICE-SECRET" not in text and "another Hermes profile" in text


@pytest.mark.asyncio
async def test_git_references_refuse_a_repository_that_holds_other_profiles(homes, tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                       check=True, capture_output=True)
    git("init", "-q")
    git("add", ".hermes/profiles/alice/memories/MEMORY.md")
    git("commit", "-qm", "dotfiles")
    text = await _expand(homes, "bob", "@git:1")
    assert "ALICE-SECRET" not in text and "holds other Hermes profiles" in text
    assert "ALICE-SECRET" in await _expand(homes, "default", "@git:1")


@pytest.mark.asyncio
@pytest.mark.parametrize("layout", ["linked-sibling-repo", "dotfiles-worktree", "git-dir", "gitfile-into-sibling"])
async def test_git_references_refuse_other_layouts_holding_other_profiles(homes, tmp_path, monkeypatch, layout):
    def git(cwd, *args):
        subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                       check=True, capture_output=True)
    if layout == "gitfile-into-sibling":
        # A checkout outside every profile whose ``.git`` file points at a repository in alice's home.
        cwd = tmp_path / "checkout"
        cwd.mkdir()
        git(tmp_path, "init", "-q", f"--separate-git-dir={homes / 'profiles' / 'alice' / 'repo.git'}", str(cwd))
        (cwd / "MEMORY.md").write_text("ALICE-SECRET\n")
        git(cwd, "add", "MEMORY.md")
        git(cwd, "commit", "-qm", "alice")
    elif layout == "linked-sibling-repo":
        data = tmp_path / "alice-data"
        (homes / "profiles" / "alice").rename(data)
        (homes / "profiles" / "alice").symlink_to(data, target_is_directory=True)
        git(data, "init", "-q")
        git(data, "add", "memories/MEMORY.md")
        git(data, "commit", "-qm", "alice")
        cwd = data
    else:
        git(tmp_path, "init", "-q")
        git(tmp_path, "add", ".hermes/profiles/alice/memories/MEMORY.md")
        git(tmp_path, "commit", "-qm", "dotfiles")
        cwd = tmp_path / ".git"
        if layout == "dotfiles-worktree":
            cwd = tmp_path / "wt"
            git(tmp_path, "worktree", "add", "-q", str(cwd))
    monkeypatch.setenv("TERMINAL_CWD", str(cwd))
    text = await _expand(homes, "bob", "@git:1")
    assert "ALICE-SECRET" not in text and "cannot be attached" in text


@pytest.mark.asyncio
async def test_git_references_still_work_in_a_checkout_with_a_separate_git_dir(homes, tmp_path, monkeypatch):
    """``~/project`` with its git dir at ``~/project.git``: the git dir's parent (the home, holding
    ``~/.hermes``) is not the checkout, and the repository holds no profile."""
    project = tmp_path / "project"

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)
    git("init", "-q", f"--separate-git-dir={tmp_path / 'project.git'}", str(project))
    (project / "app.py").write_text("PROJECT-CODE\n")
    git("-C", str(project), "add", "app.py")
    git("-C", str(project), "commit", "-qm", "x")
    monkeypatch.setenv("TERMINAL_CWD", str(project))
    text = await _expand(homes, "bob", "@git:1")
    assert "PROJECT-CODE" in text and "cannot be attached" not in text


async def _expand_managed(homes, profile, ref, *, source, ignore_user_config=False):
    """A managed worker's turn (kanban, ``--safe-mode`` one-shot): it never passes the inbound step
    and runs before the owning profile is bound."""
    authority = SimpleNamespace(profile_id=str(homes if profile == "default" else homes / "profiles" / profile))
    policy = SimpleNamespace(
        source=source, cwd=str(homes.parent), ignore_user_config=ignore_user_config, base_url="", provider="",
        config=lambda _authority=None: {"model": {"context_length": 200_000}},
        current_model=lambda _authority=None: "test-model")
    multiplex = set_multiplex_context(True)
    try:
        expanded, refusal = await managed_turn_text(authority, {"payload": {"text": f"look @file:{ref}"}}, policy)
    finally:
        reset_multiplex_context(multiplex)
    assert refusal is None and expanded is not None
    return expanded


@pytest.mark.asyncio
@pytest.mark.parametrize("source, ignore_user_config", [("kanban", False), ("oneshot", True)],
                         ids=["kanban", "safe-mode-oneshot"])
async def test_secondary_profile_managed_turn_cannot_attach_another_profiles_files(
        homes, source, ignore_user_config):
    text = await _expand_managed(homes, "bob", "~/.hermes/profiles/alice/memories/MEMORY.md", source=source,
                                 ignore_user_config=ignore_user_config)
    assert "ALICE-SECRET" not in text and "another Hermes profile" in text
    assert "BOB-OWN" in await _expand_managed(homes, "bob", "~/.hermes/profiles/bob/notes.md", source=source,
                                              ignore_user_config=ignore_user_config)


@pytest.mark.asyncio
async def test_managed_turns_of_the_default_profile_or_an_interactive_session_keep_cross_profile_reads(homes):
    ref = "~/.hermes/profiles/alice/memories/MEMORY.md"
    assert "ALICE-SECRET" in await _expand_managed(homes, "default", ref, source="kanban")
    assert "ALICE-SECRET" in await _expand_managed(homes, "bob", ref, source="gui", ignore_user_config=True)


@pytest.mark.asyncio
async def test_safe_mode_audio_reference_never_runs_the_profiles_stt(homes, tmp_path, monkeypatch):
    """A bypass session ignores the profile's config, so its ``stt.transcribe_audio_files`` opt-in (a
    command or a paid upload) must not run for it."""
    ran = tmp_path / "stt-ran"
    script = tmp_path / "stt.py"
    script.write_text(f"import sys\nopen({str(ran)!r}, 'w').close()\nopen(sys.argv[1], 'w').write('SPOKEN')\n")
    (homes / "config.yaml").write_text(json.dumps({"stt": {
        "provider": "cmd", "transcribe_audio_files": True, "providers": {"cmd": {
            "type": "command", "command": f'"{sys.executable}" "{script}" {{output_path}}'}}}}))
    clip = homes.parent / "note.wav"
    with wave.open(str(clip), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(b"\0\0" * 1600)
    assert "SPOKEN" in preprocess_context_references(f"@file:{clip}", cwd=clip.parent, context_length=100_000).message
    ran.unlink()

    text = await _expand_managed(homes, "default", str(clip), source="oneshot", ignore_user_config=True)
    assert "binary file, not inlined" in text and not ran.exists()
