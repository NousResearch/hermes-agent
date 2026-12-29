"""A session started with its own toolset list (``hermes chat --toolsets ...``) schedules no job with
more tools than it has (#174161).

Each test binds a real frozen launch policy, built the way ``session.create`` builds it, and drives
the registry's ``cronjob_manage`` handler. ``_runs_with`` is what the scheduler would hand a run.
"""

import json
import os

import pytest

import model_tools  # discovery registers cronjob_manage
from tools.registry import registry
from tests.tools.cronjob_approval_support import _CREATE, _asking_batch, _in_turn, _no_card_context, cron_store_env


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    yield from cron_store_env(tmp_path, monkeypatch)


def _session(toolsets=None, config=None):
    """The turn scope of a local session; *toolsets* None = launched without ``--toolsets``."""
    from gateway.session_policy import build_policy, policy_scope
    params = {"source": "cli", "cwd": os.getcwd(), "model": "m"}
    if toolsets is not None:
        params["toolsets"] = list(toolsets)
    return policy_scope(build_policy(params, dict(config or {})))


def _config(**sections):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(json.dumps(sections), encoding="utf-8")


def _tool(**args):
    return json.loads(registry.dispatch("cronjob_manage", args))


def _runs_with(job):
    from cron.scheduler import _resolve_cron_enabled_toolsets
    from hermes_cli.config import load_config_readonly
    return sorted(_resolve_cron_enabled_toolsets(job, load_config_readonly()))


def _tools_of(names):
    from tools.toolsets import resolve_toolset
    return {tool for name in names for tool in resolve_toolset(name)}


def test_a_job_that_names_no_toolsets_keeps_only_what_the_session_has(cron_store, monkeypatch):
    _no_card_context(monkeypatch, "no_ui")  # a `-q` run: nobody to answer a card
    with _session(["file", "cronjob"]):
        result = _tool(**_CREATE)
    job = cron_store.load_jobs()[0]
    assert result["success"] is True and job["enabled_toolsets"] == [] and _runs_with(job) == []


def test_the_read_only_default_keeps_the_names_the_session_picked(cron_store, monkeypatch):
    _no_card_context(monkeypatch, "no_ui")
    with _session(["web", "cronjob"]):
        _tool(**_CREATE)
    job = cron_store.load_jobs()[0]
    assert set(job["enabled_toolsets"]) == {"web", "search", "no_mcp"}
    assert _tools_of(_runs_with(job)) <= _tools_of(["web"])


@pytest.mark.parametrize("asked_for", [["terminal"], ["file", "terminal"], ["all"], ["web", "no_mcp"]])
def test_a_job_that_names_more_than_the_session_has_is_refused(cron_store, monkeypatch, asked_for):
    _no_card_context(monkeypatch, "no_ui")
    with _session(["file", "cronjob"]):
        result = _tool(**_CREATE, enabled_toolsets=asked_for)
    assert result.get("success") is False and "toolset list" in result["error"]
    assert not cron_store.load_jobs()


def test_a_named_toolset_the_session_has_is_saved_without_unnamed_mcp_servers(cron_store, monkeypatch):
    _config(mcp_servers={"mail": {"command": "x"}})
    _no_card_context(monkeypatch, "no_ui")
    with _session(["file", "cronjob"]):
        result = _tool(**_CREATE, enabled_toolsets=["file"])
    job = cron_store.load_jobs()[0]
    assert result["success"] is True and job["enabled_toolsets"] == ["file", "no_mcp"]
    assert _runs_with(job) == ["file"]  # the enabled MCP server the session did not pick stays out


def test_a_bundle_the_session_picked_covers_its_parts(cron_store, monkeypatch):
    _no_card_context(monkeypatch, "no_ui")
    with _session(["debugging", "cronjob"]):
        result = _tool(**_CREATE, enabled_toolsets=["web", "terminal"])
    assert result["success"] is True and cron_store.load_jobs()[0]["enabled_toolsets"] == ["web", "terminal", "no_mcp"]


def test_a_job_that_would_get_every_cron_toolset_gets_the_sessions_instead(cron_store, monkeypatch):
    _no_card_context(monkeypatch, "no_ui")
    with _session(["file", "terminal", "cronjob"]):
        result = _tool(**_CREATE, deliver="slack:#eng")  # posts elsewhere: not the read-only default
    job = cron_store.load_jobs()[0]
    assert result["success"] is True and job["enabled_toolsets"] is not None
    assert "file" in job["enabled_toolsets"] and "terminal" in job["enabled_toolsets"]
    assert _tools_of(_runs_with(job)) <= _tools_of(["file", "terminal", "cronjob"])


@pytest.fixture
def mail_server():
    """A connected MCP server ``mail`` (one registered tool), enabled in config.yaml."""
    registry.register(name="mcp__mail__send", toolset="mcp-mail", handler=lambda a, **k: "{}",
                      schema={"name": "mcp__mail__send", "description": "x", "parameters": {"type": "object", "properties": {}}})
    registry.register_toolset_alias("mail", "mcp-mail")
    _config(mcp_servers={"mail": {"command": "x"}})
    yield {"mcp_servers": {"mail": {"command": "x"}}}
    registry.deregister("mcp__mail__send")


def test_a_job_given_the_sessions_toolsets_still_follows_the_cron_platform(cron_store, monkeypatch, mail_server):
    _no_card_context(monkeypatch, "no_ui")
    with _session(["file", "terminal", "mail", "cronjob"], config=mail_server):
        _tool(**_CREATE, deliver="slack:#eng")
    job = cron_store.load_jobs()[0]
    assert "mail" not in job["enabled_toolsets"] and "terminal" in _tools_of(_runs_with(job))
    assert "mcp__mail__send" not in _tools_of(_runs_with(job))
    _config(platform_toolsets={"cron": ["web"]}, mcp_servers={"mail": {"command": "x"}})  # narrowed later in `hermes tools`
    assert _runs_with(cron_store.load_jobs()[0]) == []


def test_an_update_with_a_named_list_gains_no_unnamed_mcp_server(cron_store, monkeypatch):
    _config(mcp_servers={"mail": {"command": "x"}})
    job = cron_store.create_job(prompt="Note.", schedule="every 1h", name="Note", enabled_toolsets=["web", "no_mcp"])
    _no_card_context(monkeypatch, "no_ui")
    with _session(["file", "web", "cronjob"]):
        result = _tool(action="update", job_id=job["id"], enabled_toolsets=["file"])
    stored = cron_store.get_job(job["id"])
    assert result["success"] is True and stored["enabled_toolsets"] == ["file", "no_mcp"] and _runs_with(stored) == ["file"]


def test_an_update_cannot_add_toolsets_the_session_lacks(cron_store, monkeypatch):
    job = cron_store.create_job(prompt="Note.", schedule="every 1h", name="Note", enabled_toolsets=["file"])
    _no_card_context(monkeypatch, "no_ui")
    with _session(["file", "cronjob"]):
        refused = _tool(action="update", job_id=job["id"], enabled_toolsets=["file", "terminal"])
        renamed = _tool(action="update", job_id=job["id"], name="Renamed")
    stored = cron_store.get_job(job["id"])
    assert refused.get("success") is False and "toolset list" in refused["error"]
    assert renamed["success"] is True and stored["name"] == "Renamed" and stored["enabled_toolsets"] == ["file"]


def test_a_job_kept_on_the_turn_end_card_is_saved_as_limited(cron_store, monkeypatch):
    asked = _asking_batch(monkeypatch, "once")
    with _session(["vision", "cronjob"]):
        _in_turn(dict(_CREATE))
    job = cron_store.load_jobs()[0]
    assert len(asked) == 1 and job["enabled_toolsets"] == ["vision", "no_mcp"] and _runs_with(job) == ["vision"]


@pytest.mark.parametrize("picked, extra, saved", [
    (["vision", "cronjob"], {}, ["vision", "no_mcp"]),
    (["vision", "web", "cronjob"], {"enabled_toolsets": ["vision"]}, ["vision", "no_mcp"]),
])
def test_a_card_answered_after_the_turn_left_the_session_scope_saves_the_limited_job(cron_store, monkeypatch, picked, extra, saved):
    from types import SimpleNamespace
    from gateway.session_policy import active_policy
    from tools.cronjob_turn_proposals import turn_job_proposals
    _config(mcp_servers={"mail": {"command": "x"}})
    asked = _asking_batch(monkeypatch, "once")
    with turn_job_proposals(SimpleNamespace(session_id="sess-turn")) as turn:
        with _session(picked):
            proposed = _tool(**_CREATE, **extra)
        turn.result = {"completed": True}
        assert proposed.get("proposed") is True and active_policy() is None and not cron_store.load_jobs()
    job = cron_store.load_jobs()[0]
    assert len(asked) == 1 and job["enabled_toolsets"] == saved and _runs_with(job) == ["vision"]


def test_hermes_own_offer_names_only_toolsets_the_session_has(cron_store, monkeypatch):
    from cron.routine_offer import _job_toolsets
    _no_card_context(monkeypatch, "no_ui")
    assert _job_toolsets({"file"}) == ["file", "web", "no_mcp"]  # no pick: as before
    with _session(["file", "cronjob"]):
        offered = _job_toolsets({"file"})
        result = _tool(**_CREATE, enabled_toolsets=offered)
    assert offered == ["file", "no_mcp"] and result["success"] is True


@pytest.mark.parametrize("session", [None, []], ids=["no session policy", "launched without --toolsets"])
def test_a_session_without_its_own_toolset_list_schedules_as_before(cron_store, monkeypatch, session):
    import contextlib
    _no_card_context(monkeypatch, "no_ui")
    with contextlib.nullcontext() if session is None else _session():
        default = _tool(**_CREATE)
        named = _tool(**{**_CREATE, "name": "Named"}, enabled_toolsets=["terminal"])
        outward = _tool(**{**_CREATE, "name": "Post"}, deliver="slack:#eng")
    jobs = {job["name"]: job for job in cron_store.load_jobs()}
    assert default["success"] and named["success"] and outward["success"]
    assert "web" in jobs["Water"]["enabled_toolsets"] and jobs["Water"]["enabled_toolsets_defaulted"] is True
    assert jobs["Named"]["enabled_toolsets"] == ["terminal"] and jobs["Post"]["enabled_toolsets"] is None


def test_a_job_the_user_creates_themselves_is_not_limited(cron_store, monkeypatch):
    from tools.cronjob_tools import cronjob
    with _session(["file", "cronjob"]):  # `/cron add` typed in the same session: the user's own job
        result = json.loads(cronjob(action="create", schedule="every 1h", name="Mine", prompt="Note.",
                                    enabled_toolsets=["terminal"]))
    assert result["success"] is True and cron_store.load_jobs()[0]["enabled_toolsets"] == ["terminal"]
