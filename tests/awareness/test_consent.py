"""Turning watching on and off: one job, the stored id, and who may do it."""

import threading
from contextlib import closing

import pytest

from awareness import consent, store
from awareness.status import status
from cron import jobs
from hermes_cli.config import load_config_readonly, save_config
from hermes_constants import get_hermes_home
from tools.connectors.gateway.errors import GatewayAuthError


class _Portal:
    rows = [{"connectionId": "ca_1", "connector": "gmail", "alias": "work", "status": "active"},
            {"connectionId": "ca_2", "connector": "gmail", "label": "me@home.example", "status": "expired"},
            {"connectionId": "ca_0", "connector": "gmail", "alias": "old", "status": "active", "disabled": True}]

    def list_accounts(self):
        return self.rows


def _jobs():
    return [job for job in jobs.load_jobs() if job.get("builtin")]


def test_two_accounts_turned_on_at_once_share_one_job(apps):
    threads = [threading.Thread(target=consent.set_watching, args=(name, True)) for name in ("mcp:mail", "mcp:mail2")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert {a.key for a in consent.watched()} == {"mcp:mail", "mcp:mail2"}
    assert len(_jobs()) == 1
    consent.set_watching("mcp:mail", False)
    assert len(_jobs()) == 1
    consent.set_watching("mcp:mail2", False)
    assert _jobs() == [] and status()["accounts"] == []


def test_a_hosted_account_is_stored_by_its_connection_id(monkeypatch):
    monkeypatch.setattr(consent, "PortalConnectorClient", _Portal)
    with pytest.raises(consent.WatchRefused, match="gmail/work"):
        consent.set_watching("gmail", True)
    with pytest.raises(consent.WatchRefused, match="called old"):  # replaced by another account
        consent.set_watching("gmail/old", True)
    account, _ = consent.set_watching("gmail@ca_2", True)
    assert consent.set_watching("gmail/me@home.example", True) == (account, False)
    assert account.key == "gmail@ca_2" and "--reconnect" in account.warning
    consent.set_watching("gmail/work", True)
    assert load_config_readonly()["tools"]["connectors"]["watch"] == ["gmail/me@home.example@ca_2", "gmail/work@ca_1"]

    def signed_out(self):
        raise GatewayAuthError("no", code="NO_TOKEN", status=401)

    monkeypatch.setattr(_Portal, "list_accounts", signed_out)
    assert consent.set_watching("gmail/work", False)[1] is True  # turning off needs no sign-in


def test_a_replaced_account_can_be_told_apart_and_turned_off(apps):
    save_config({"tools": {"connectors": {"watch": ["gmail@ca_1", "gmail@ca_2"]}}})
    assert [row["label"] for row in status()["accounts"]] == ["gmail@ca_1", "gmail@ca_2"]
    with pytest.raises(consent.WatchRefused, match="gmail@ca_1, gmail@ca_2"):
        consent.set_watching("gmail", False)
    assert consent.set_watching("gmail@ca_1", False)[1] is True
    assert [a.key for a in consent.watched()] == ["gmail@ca_2"]


@pytest.mark.parametrize("removed_from", ["default", "another agent"])
def test_removing_an_account_stops_watching_it(apps, tmp_path, monkeypatch, removed_from):
    """Accounts are shared by all agents; its switch goes away with it, so nothing else could stop the checks."""
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    save_config({"tools": {"connectors": {"watch": ["gmail/work@ca_1", "gmail/work@ca_2"]}}})
    consent._ensure_job()
    helper = get_hermes_home() / "profiles" / "helper"
    helper.mkdir(parents=True)
    token = set_hermes_home_override(helper) if removed_from == "another agent" else None
    try:
        assert consent.account_removed("ca_1") is True
        assert consent.account_removed("ca_other") is False
    finally:
        if token:
            reset_hermes_home_override(token)
    assert [a.key for a in consent.watched()] == ["gmail@ca_2"] and len(_jobs()) == 1
    assert consent.account_removed("ca_2") is True and _jobs() == []


def test_removing_an_mcp_server_stops_watching_it(apps, fire, monkeypatch):
    from hermes_cli.mcp_config import _remove_mcp_server

    save_config({"mcp_servers": {"mail": {"command": "x"}, "other": {"command": "x"}}})
    consent.set_watching("mcp:mail", True)
    fire()
    with monkeypatch.context() as patch:  # callers hold the config lock, which set_watching takes second
        patch.setattr(consent.jobs, "_jobs_lock", lambda: pytest.fail("cron's lock inside the config's can deadlock"))
        assert _remove_mcp_server("other") and [a.key for a in consent.watched()] == ["mcp:mail"]
        assert _remove_mcp_server("mail") and consent.watched() == []
    assert store.known_accounts() == {"mcp:mail"}
    fire()
    assert store.known_accounts() == set() and _jobs() == []


def test_turning_off_leaves_no_mail_text_in_the_files(apps, verdicts, fire):
    def text_left():
        folder = get_hermes_home() / "cron"
        return [name for name in ("awareness.db", "awareness.db-wal")
                if (folder / name).exists() and b"Quarterly numbers" in (folder / name).read_bytes()]

    consent.set_watching("mcp:mail", True)
    fire()
    with closing(store._open()):  # another process has the file open, so its write-ahead log stays
        apps.add("Quarterly numbers", messageText="Quarterly numbers " * 80)
        fire.start()
        assert text_left()
        consent.set_watching("mcp:mail", False)
        assert text_left() == []


def test_a_named_profile_cannot_watch(apps, tmp_path, monkeypatch):
    home = tmp_path / ".hermes" / "profiles" / "helper"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    save_config({"mcp_servers": {"mail": {"command": "x"}}, "tools": {"connectors": {"watch": ["mcp:mail"]}}})
    with pytest.raises(consent.WatchRefused, match="default profile"):
        consent.set_watching("mcp:mail", True)
    assert consent.watched() == [] and status()["watch_refusal"] == consent.DEFAULT_PROFILE_ONLY


def test_only_hermes_code_can_make_a_job_built_in_and_it_never_gets_tools(apps):
    from cron.scheduler import _resolve_cron_enabled_toolsets
    from tools.cronjob_tools import CRONJOB_SCHEMA

    assert "builtin" not in CRONJOB_SCHEMA["parameters"]["properties"]
    with pytest.raises(ValueError, match="Unknown built-in"):
        jobs.create_job("hi", "every 5m", builtin="os:system")
    plain = jobs.create_job("hi", "every 5m")
    with pytest.raises(ValueError, match="builtin"):
        jobs.update_job(plain["id"], {"builtin": "awareness"})
    consent.set_watching("mcp:mail", True)
    widened = jobs.update_job(consent.find_job()["id"], {"enabled_toolsets": ["terminal"]})
    assert _resolve_cron_enabled_toolsets(widened, {}) == []
