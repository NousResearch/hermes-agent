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


def test_restricted_inference_keeps_local_only_sessions_off_disallowed_routes(store):
    """Every attempt builds through ``_refuse_restricted_destination``: a primary or fallback route is refused for a
    local-only session (and its branch) only, loopback and listed hosts stay open, and personal settings cannot
    loosen a managed pin."""
    from types import SimpleNamespace

    from agent.error_classifier import classify_api_error
    from agent.errors import RestrictedDestinationError
    from agent.turn_api_request import _refuse_restricted_destination
    from persistence_assembly import open_persistence, profile_scope

    home, managed, _uploads = store
    remote, lan, local = "https://api.example.com/v1", "http://10.0.0.5:8080/v1", "http://127.0.0.1:9/v1"
    with open_persistence(profile_scope(home=home)) as db:
        db.sessions.patch_model_config("root", {LOCAL_ONLY_KEY: True})

        def refused(sid, url):
            try:
                _refuse_restricted_destination(SimpleNamespace(base_url=url, session_id=sid, _session_db=db))
            except RestrictedDestinationError as exc:
                return str(exc)
            return None

        assert refused("branch", remote) is None  # default: today's behaviour
        (home / "config.yaml").write_text(
            "privacy:\n  restricted_inference: allow\n  restricted_destinations: [api.example.com]\n", encoding="utf-8")
        (managed / "config.yaml").write_text(
            "privacy:\n  restricted_inference: local\n  restricted_destinations: ['10.0.0.5:8080']\n", encoding="utf-8")
        invalidate_managed_cache()
        reason = refused("branch", remote)
        assert "continues local-only session 'root'" in reason and "set by your organization" in reason
        verdict = classify_api_error(RestrictedDestinationError(reason))
        assert verdict.should_fallback and verdict.error_context["display_message"] == reason
        assert refused("root", lan) is refused("root", local) is refused("unrelated", remote) is None

        (managed / "config.yaml").write_text("privacy: [unclosed\n", encoding="utf-8")
        invalidate_managed_cache()
        assert "could not be read" in refused("root", lan)
        assert refused("root", local) is refused("unrelated", lan) is None


def test_auxiliary_and_recall_paths_keep_local_only_text_on_allowed_routes(store):
    """Auxiliary attempts (titles, compression, vision) under a local-only session's accounting context are refused
    off allowed routes, and session_search from an unrestricted session omits local-only sessions."""
    import json
    from types import SimpleNamespace

    from agent.aux_accounting import reset_accounting_context, set_accounting_context
    from agent.auxiliary_wire import prepare_chat_messages
    from agent.errors import RestrictedDestinationError
    from persistence_assembly import open_persistence, profile_scope
    from tools.session_search_tool import session_search

    home, managed, _uploads = store
    (managed / "config.yaml").write_text("privacy:\n  restricted_inference: local\n", encoding="utf-8")
    invalidate_managed_cache()
    remote = SimpleNamespace(base_url="https://api.example.com/v1")
    with open_persistence(profile_scope(home=home)) as db:
        db.sessions.patch_model_config("root", {LOCAL_ONLY_KEY: True})

        def aux(sid, client):
            token = set_accounting_context(db, sid, persistence=db)
            try:
                prepare_chat_messages(client, {"model": "m"})
            except RestrictedDestinationError as exc:
                return str(exc)
            finally:
                reset_accounting_context(token)

        assert "continues local-only session 'root'" in aux("branch", remote)
        assert "is local-only" in aux("root", SimpleNamespace())  # no readable destination
        assert aux("root", SimpleNamespace(base_url="http://127.0.0.1:9/v1")) is aux("unrelated", remote) is None

        from agent.codex_runtime import run_codex_app_server_turn

        def codex(sid):  # refused before any subprocess exists; an unmarked session goes on to the handoff
            agent = SimpleNamespace(session_id=sid, _session_db=db)
            try:
                return run_codex_app_server_turn(agent, user_message="x", original_user_message="x", messages=[],
                                                 effective_task_id="t")["error"]
            except Exception as exc:
                return type(exc).__name__

        assert "is local-only" in codex("branch") and "is local-only" not in codex("unrelated")

        listed = json.loads(session_search(query="q", current_session_id="unrelated", persistence=db))
        assert listed.get("restricted_omitted") and "root" not in json.dumps(listed.get("results"))
        assert "local-only" in session_search(session_id="root", current_session_id="unrelated", persistence=db)
        assert "restricted_omitted" not in session_search(query="q", current_session_id="branch", persistence=db)
