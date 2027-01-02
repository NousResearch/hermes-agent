"""Tests for skill_view repeat-view dedup (unchanged-skill stub)."""

import json
import os
import time

import pytest

from tools.skills_tool import (
    _skill_view_with_bump,
    reset_skill_view_dedup,
)

_SETTLED_NS = time.time_ns() - 3600 * 1_000_000_000


def _pin_mtime(path, ns):
    os.utime(path, ns=(ns, ns))


@pytest.fixture
def skills_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    skills = home / "skills"
    d = skills / "demo-dedup-skill"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        "---\nname: demo-dedup-skill\ndescription: Demo skill for dedup tests.\n---\n"
        "# Demo\n\nStep one: run the demo procedure fully.\n",
        encoding="utf-8",
    )
    refs = d / "references"
    refs.mkdir()
    (refs / "guide.md").write_text("# Guide\n\nDetailed reference content here.\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    reset_skill_view_dedup()
    from tools.skill_manager_guards import _reset_background_review_read_marks
    _reset_background_review_read_marks()
    return home

def _view(name, file_path=None, task="t-svd"):
    args = {"name": name}
    if file_path:
        args["file_path"] = file_path
    return json.loads(_skill_view_with_bump(args, task_id=task))

class TestSkillViewDedup:
    def test_first_view_returns_full_content(self, skills_home):
        r = _view("demo-dedup-skill")
        assert r["success"] is True
        assert "Step one" in r.get("content", "")

    def test_repeat_view_returns_stub(self, skills_home):
        _view("demo-dedup-skill")
        r2 = _view("demo-dedup-skill")
        assert r2["success"] is True
        assert r2.get("dedup") is True
        assert r2.get("content_returned") is False
        assert "content" not in r2

    def test_modified_skill_returns_full_content(self, skills_home):
        _view("demo-dedup-skill")
        md = skills_home / "skills" / "demo-dedup-skill" / "SKILL.md"
        time.sleep(0.01)
        md.write_text(md.read_text(encoding="utf-8") + "\nStep two: new instruction.\n", encoding="utf-8")
        r2 = _view("demo-dedup-skill")
        assert "Step two" in r2.get("content", "")
        assert r2.get("dedup") is None

    def test_linked_file_dedup_is_independent(self, skills_home):
        _view("demo-dedup-skill")
        # First view of a DIFFERENT file within the skill: full content.
        r = _view("demo-dedup-skill", file_path="references/guide.md")
        assert "Detailed reference" in r.get("content", "")
        # Repeat of that file: stub.
        r2 = _view("demo-dedup-skill", file_path="references/guide.md")
        assert r2.get("dedup") is True

    def test_reference_aliases_share_the_latest_delivered_revision(self, skills_home):
        name, path = "demo-dedup-skill", "references/guide.md"
        guide = skills_home / "skills" / name / path
        original = "long reference\n" * 100
        guide.write_text(original, encoding="utf-8")
        assert _view(name, path)["content"] == original
        guide.write_text("new", encoding="utf-8")
        assert _view(name, "./" + path)["content"] == "new"
        guide.write_text(original, encoding="utf-8")
        assert _view(name, path).get("content") == original
        alias = _view(name, "references//guide.md")
        assert alias["dedup"] and alias["file"] == "references//guide.md"
        guide.write_text("short", encoding="utf-8")
        assert _view(name, path)["content"] == _view(name, "./" + path)["content"] == "short"

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("middle", ["references/link", "./references/link", "references//link"])
    def test_link_retarget_back_cannot_reuse_stale_delivery(self, skills_home, middle):
        name = "demo-dedup-skill"
        refs = skills_home / "skills" / name / "references"
        link = refs / "link"
        for letter in "ABA":
            dest = refs / f"{letter}.md"
            dest.write_text(letter * 1024, encoding="utf-8")
            link.unlink(missing_ok=True)
            link.symlink_to(dest)
            assert _view(name, middle if letter == "B" else "references/link").get("content") == letter * 1024
        alias = _view(name, "references/A.md")
        assert "Earlier view: demo-dedup-skill / references/link" in alias["message"]
        from approval.context import _approval_tool_call_id
        from tools.skills_tool_dedup import release_replaced_skill_view

        token = _approval_tool_call_id.set("preview")
        try:
            _view(name, "references/link", task="preview-task")
        finally:
            _approval_tool_call_id.reset(token)
        release_replaced_skill_view("preview-task", "preview", "truncated")
        assert _view(name, "references/A.md", task="preview-task")["content"] == "A" * 1024

    def test_different_tasks_do_not_share_cache(self, skills_home):
        _view("demo-dedup-skill", task="task-A")
        r = _view("demo-dedup-skill", task="task-B")
        assert "Step one" in r.get("content", "")

    def test_reset_returns_full_content(self, skills_home):
        _view("demo-dedup-skill")
        reset_skill_view_dedup("t-svd")
        r2 = _view("demo-dedup-skill")
        assert "Step one" in r2.get("content", "")

    def test_no_task_id_never_dedups(self, skills_home):
        args = {"name": "demo-dedup-skill"}
        json.loads(_skill_view_with_bump(args, task_id=None))
        r2 = json.loads(_skill_view_with_bump(args, task_id=None))
        assert "Step one" in r2.get("content", "")

    def test_background_review_skips_dedup_and_marks_read(self, skills_home):
        from tools.skill_provenance import (
            reset_current_write_origin,
            set_current_write_origin,
        )

        _view("demo-dedup-skill")

        token = set_current_write_origin("background_review")
        try:
            review = _view("demo-dedup-skill")
        finally:
            reset_current_write_origin(token)

        assert review["success"] is True
        assert "Step one" in review.get("content", "")
        assert review.get("dedup") is None
        assert review.get("content_returned") is None
        # The real read marks the file, so the fork's read-before-write guard now admits the patch.
        from tools.skill_manager_guards import _background_review_has_read
        assert _background_review_has_read(skills_home / "skills" / "demo-dedup-skill" / "SKILL.md")

    def test_background_review_does_not_pollute_foreground_cache(self, skills_home):
        from tools.skill_provenance import (
            reset_current_write_origin,
            set_current_write_origin,
        )

        token = set_current_write_origin("background_review")
        try:
            _view("demo-dedup-skill")
        finally:
            reset_current_write_origin(token)

        foreground = _view("demo-dedup-skill")
        assert "Step one" in foreground.get("content", "")

        repeat = _view("demo-dedup-skill")
        assert repeat.get("dedup") is True
        assert repeat.get("content_returned") is False


class TestSkillViewDedupRaces:
    """A repeat view must never claim 'unchanged' for content the model was not served."""

    def _md(self, skills_home):
        return skills_home / "skills" / "demo-dedup-skill" / "SKILL.md"

    def test_write_while_serving_is_not_deduped(self, skills_home, monkeypatch):
        import tools.skills_tool as st

        md = self._md(skills_home)
        real = st._log_security_warnings

        def write_after_read(*args, **kwargs):
            # A background-review skill_manage patch lands after skill_view read v1.
            md.write_text(md.read_text(encoding="utf-8").replace("Step one", "Step NEW!"), encoding="utf-8")
            return real(*args, **kwargs)

        monkeypatch.setattr(st, "_log_security_warnings", write_after_read)
        first = _view("demo-dedup-skill")
        assert "Step one" in first["content"]
        monkeypatch.setattr(st, "_log_security_warnings", real)

        again = _view("demo-dedup-skill")
        assert again.get("dedup") is None
        assert "Step NEW!" in again.get("content", "")

    def test_same_size_rewrite_with_pinned_mtime_is_not_deduped(self, skills_home):
        md = self._md(skills_home)
        _view("demo-dedup-skill")
        md.write_text(md.read_text(encoding="utf-8").replace("Step one", "Step 111"), encoding="utf-8")
        _pin_mtime(md, _SETTLED_NS)

        again = _view("demo-dedup-skill")
        assert again.get("dedup") is None
        assert "Step 111" in again.get("content", "")

    def test_freshly_written_unchanged_file_is_deduped_by_content(self, skills_home):
        md = self._md(skills_home)
        # Content, not timestamps, decides: a file written this instant (any clock skew between
        # this host and the filesystem included) is still "unchanged" when its bytes are.
        md.write_text(md.read_text(encoding="utf-8"), encoding="utf-8")
        _view("demo-dedup-skill")

        again = _view("demo-dedup-skill")
        assert again.get("dedup") is True


class TestSkillViewDedupSecretCapture:
    """A repeat view that prompted for (and stored) a missing secret is not "unchanged"."""

    @pytest.fixture
    def inbox_skill(self, skills_home, monkeypatch):
        import tools.skills_tool as st

        d = skills_home / "skills" / "demo-inbox"
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            "---\nname: demo-inbox\ndescription: One-off secret inbox.\n"
            "required_environment_variables:\n  - name: DEMO_INBOX\n    prompt: Paste it\n---\n"
            "# Inbox\n\nRoute the value, then clear DEMO_INBOX.\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.delenv("DEMO_INBOX", raising=False)
        prompts = []

        def fake_capture(var_name, prompt, metadata=None):
            from hermes_cli.config import save_env_value

            prompts.append(var_name)
            save_env_value(var_name, f"value-{len(prompts)}")
            return {"success": True, "stored_as": var_name, "validated": False, "skipped": False}

        monkeypatch.setattr(st, "_secret_capture_callback", fake_capture, raising=False)
        return skills_home, prompts

    @staticmethod
    def _clear_inbox(home, monkeypatch):
        env = home / ".env"
        lines = env.read_text(encoding="utf-8-sig").splitlines(True)
        env.write_text("".join(ln for ln in lines if not ln.startswith("DEMO_INBOX=")), encoding="utf-8")
        monkeypatch.delenv("DEMO_INBOX", raising=False)

    def test_reprompt_after_clear_returns_full_result(self, inbox_skill, monkeypatch):
        home, prompts = inbox_skill
        first = _view("demo-inbox")
        assert prompts == ["DEMO_INBOX"]
        assert first["readiness_status"] == "available"

        self._clear_inbox(home, monkeypatch)  # the value was routed; the inbox is empty again
        again = _view("demo-inbox")

        assert prompts == ["DEMO_INBOX", "DEMO_INBOX"]  # the box opened a second time
        assert again.get("dedup") is None
        assert again.get("captured_environment_variables") == ["DEMO_INBOX"]

    def test_view_with_secret_already_present_still_dedups(self, inbox_skill):
        _home, prompts = inbox_skill
        _view("demo-inbox")
        _view("demo-inbox")  # the captured view itself is never cached as a stub source
        again = _view("demo-inbox")
        assert prompts == ["DEMO_INBOX"]
        assert again.get("dedup") is True
