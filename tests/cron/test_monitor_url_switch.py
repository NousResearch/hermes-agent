"""``cron.monitor_url_enabled: false`` (#162992): no ``monitor_url`` is stored and none is fetched.

A real loopback HTTP server counts requests; ``security.allow_private_urls`` lets the monitor reach
it, so a refusal seen here is the switch and never the private-address check.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import hermes_yaml as yaml
import model_tools  # discovery registers cronjob_manage
from tools.registry import registry


@pytest.fixture
def receiver():
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            body = b"page v1"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/page", hits
    server.shutdown()
    server.server_close()


def _configure(enabled):
    """Write the profile's config.yaml; *enabled* None leaves the key out (the default)."""
    from hermes_cli.config import get_config_path

    cron = {} if enabled is None else {"monitor_url_enabled": enabled}
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"security": {"allow_private_urls": True}, "cron": cron}), encoding="utf-8")


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    from cron import jobs

    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(name, raising=False)
    with jobs.use_cron_store(tmp_path):
        yield jobs
    _configure(None)


def _tool(**args):
    return json.loads(registry.dispatch("cronjob_manage", args))


def _url_job(jobs, url):
    return jobs.create_job(prompt="Say what changed.", schedule="every 1h", name="watch", monitor_url=url,
                           deliver="local")


def test_default_keeps_url_monitors_working(cron_store, receiver):
    from cron.monitor import check_monitor

    url, hits = receiver
    _configure(None)
    job = _url_job(cron_store, url)
    outcome = check_monitor(job, commit=False)
    assert outcome.ok and outcome.changed and hits == ["/page"]


@pytest.mark.parametrize("off", [False, "false", "off", 0])
def test_stored_url_monitor_is_not_fetched_when_off(cron_store, receiver, off):
    from cron.monitor import check_monitor

    url, hits = receiver
    _configure(None)
    job = _url_job(cron_store, url)  # stored while the feature was on
    assert check_monitor(job, commit=False).ok and len(hits) == 1  # the receiver works
    _configure(off)
    for _tick in range(2):
        outcome = check_monitor(cron_store.get_job(job["id"]), commit=False)
        assert not outcome.ok and "cron.monitor_url_enabled" in outcome.error
    assert len(hits) == 1  # no request left the host


def test_switch_off_alert_names_the_setting(cron_store):
    from cron.jobs_invariants import MONITOR_URL_DISABLED_FAILURE
    from cron.scheduler_failure_copy import source_failure_notice

    notice = source_failure_notice("watch", "abc123", MONITOR_URL_DISABLED_FAILURE)
    assert notice is not None and "cron.monitor_url_enabled: false" in notice


def test_monitor_script_and_plain_jobs_unaffected_when_off(cron_store, receiver):
    from cron.monitor import check_monitor
    from hermes_constants import get_hermes_home

    _configure(False)
    scripts = get_hermes_home() / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "probe.py").write_text("print('v1')\n", encoding="utf-8")
    job = cron_store.create_job(prompt="Say what changed.", schedule="every 1h", name="script-watch",
                                monitor_script="probe.py", deliver="local")
    outcome = check_monitor(job, commit=False)
    assert outcome.ok and outcome.changed
    assert cron_store.create_job(prompt="Daily note.", schedule="every 1h", name="plain", deliver="local")["id"]


def test_core_create_refuses_a_monitor_url_when_off(cron_store, receiver):
    url, hits = receiver
    _configure(False)
    with pytest.raises(ValueError, match="cron.monitor_url_enabled"):
        _url_job(cron_store, url)
    assert cron_store.list_jobs(include_disabled=True) == [] and hits == []


def test_tool_create_refuses_a_monitor_url_when_off(cron_store, receiver):
    url, hits = receiver
    _configure(False)
    result = _tool(action="create", schedule="every 1h", name="watch", prompt="Say what changed.", monitor=url)
    assert "cron.monitor_url_enabled" in json.dumps(result) and result.get("success") is not True
    assert cron_store.list_jobs(include_disabled=True) == [] and hits == []


@pytest.mark.parametrize("on", [None, True], ids=["key absent", "true"])
def test_tool_create_still_works_when_on(cron_store, receiver, on):
    url, _hits = receiver
    _configure(on)
    result = _tool(action="create", schedule="every 1h", name="watch", prompt="Say what changed.", monitor=url)
    assert result.get("success") is True and cron_store.list_jobs()[0]["monitor_url"] == url


def test_update_refuses_setting_a_monitor_url_when_off(cron_store, receiver):
    url, hits = receiver
    _configure(False)
    job = cron_store.create_job(prompt="Daily note.", schedule="every 1h", name="plain", deliver="local")
    with pytest.raises(ValueError, match="cron.monitor_url_enabled"):
        cron_store.update_job(job["id"], {"monitor_url": url})
    result = _tool(action="update", job_id=job["id"], monitor=url)
    assert "cron.monitor_url_enabled" in json.dumps(result) and result.get("success") is not True
    assert not cron_store.get_job(job["id"]).get("monitor_url") and hits == []


def test_stored_url_monitor_can_still_be_edited_and_cleared_when_off(cron_store, receiver):
    url, _hits = receiver
    _configure(None)
    job = _url_job(cron_store, url)
    _configure(False)
    assert cron_store.update_job(job["id"], {"script": None, "name": "renamed"})["name"] == "renamed"
    cleared = cron_store.update_job(job["id"], {"monitor_url": None})
    assert not cleared.get("monitor_url")


def test_a_url_that_reached_the_store_another_way_is_not_fetched_when_off(cron_store, receiver):
    """A distribution install or a restored backup writes job records without the create/update
    checks; the run still makes no request."""
    from cron.monitor import check_monitor

    url, hits = receiver
    _configure(False)
    job = cron_store.create_job(prompt="Say what changed.", schedule="every 1h", name="imported", deliver="local")
    jobs = cron_store.load_jobs()
    jobs[0]["monitor_url"] = url
    cron_store.save_jobs(jobs)
    outcome = check_monitor(cron_store.get_job(job["id"]), commit=False)
    assert not outcome.ok and "cron.monitor_url_enabled" in outcome.error and hits == []
