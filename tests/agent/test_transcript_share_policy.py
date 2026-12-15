"""Trace upload honours organization data rules and local-only sessions before anything leaves the machine.

``_do_upload`` is the only function that talks to the network; each case records whether it was reached.
"""
import pytest

from agent import trace_upload
from hermes_cli.managed_scope import invalidate_managed_cache
from hermes_constants import get_hermes_home
from persistence.conversation.sessions import LOCAL_ONLY_KEY, SessionLineageKind


@pytest.fixture
def store(monkeypatch, tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    home = get_hermes_home()
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "root", "cli")
        seed_session(db, "branch", "cli", parent_session_id="root", lineage_kind=SessionLineageKind.BRANCH)
        seed_session(db, "unrelated", "cli")
        for sid in ("root", "branch", "unrelated"):
            seed_messages(db, sid, {"role": "user", "content": f"q {sid}"}, {"role": "assistant", "content": "a"})
    uploads = []
    monkeypatch.setattr(trace_upload, "_do_upload", lambda jsonl, **kw: uploads.append(kw["session_id"]) or "sent")
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    invalidate_managed_cache()
    yield home, managed, uploads
    invalidate_managed_cache()


def _upload(home, sid, **kw):
    return trace_upload.upload_session_trace(sid, db_path=home / "state.db", token="hf_test", **kw)


def test_local_only_session_and_its_continuations_never_upload(store):
    from persistence_assembly import open_persistence, profile_scope

    home, _managed, uploads = store
    with open_persistence(profile_scope(home=home)) as db:
        db.sessions.patch_model_config("root", {LOCAL_ONLY_KEY: True})

    assert "local-only" in _upload(home, "root")
    assert "continues local-only session 'root'" in _upload(home, "branch")
    assert uploads == []
    assert _upload(home, "unrelated") == "sent"
    assert uploads == ["unrelated"]


def test_managed_rule_beats_personal_settings_and_a_stale_policy_blocks_only_transfers(store):
    home, managed, uploads = store
    (home / "config.yaml").write_text("privacy:\n  trace_upload: allow\n", encoding="utf-8")
    (managed / "config.yaml").write_text("privacy:\n  trace_upload: private\n", encoding="utf-8")

    assert "set by your organization" in _upload(home, "unrelated", private=False)
    assert "--no-redact" in _upload(home, "unrelated", redact=False)
    assert uploads == []
    assert _upload(home, "unrelated") == "sent"

    (managed / "config.yaml").write_text("privacy:\n  trace_upload: off\n", encoding="utf-8")  # YAML reads False
    assert "turned off" in _upload(home, "unrelated")

    (managed / "config.yaml").write_text("privacy: [unclosed\n", encoding="utf-8")
    assert "could not be read" in _upload(home, "unrelated")
    assert uploads == ["unrelated"]
    messages, _meta = trace_upload.load_session_messages("unrelated", db_path=home / "state.db")
    assert trace_upload.build_trace_jsonl(messages, session_id="unrelated").count("\n") == 2
