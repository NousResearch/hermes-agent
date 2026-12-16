"""The scheduling review names where a job's reports will really go, from the chat that confirms it.

Drives the gateway's real /suggestions origin builder and command handler over a real store, real
config.yaml and real cron jobs: a Slack review from workspace T111 cannot be confirmed from T222 with
the same channel/thread ids, and an ``in_channel`` surface reviews the channel the delivery posts to.
"""

import importlib
import re

import pytest

from gateway.config import Platform
from gateway.session import SessionSource


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "model: test-model\n"
        "platforms:\n"
        "  slack:\n"
        "    enabled: true\n"
        "    extra:\n"
        "      cron_continuable_surface: in_channel\n",
        encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    import cron.suggestions as s
    importlib.reload(s)
    return s


def _slack(team: str) -> dict:
    from gateway.run import _command_origin_for_source
    return _command_origin_for_source(SessionSource(
        platform=Platform.SLACK, chat_id="C0SAME", chat_type="group", thread_id="1700000000.000100",
        user_id="U1", scope_id=team))


def _suggest(store):
    return store.add_suggestion(
        title="Digest", description="d", source="catalog", dedup_key="digest",
        job_spec={"prompt": "summarize the day", "schedule": "every 1d", "name": "Digest", "deliver": "origin"})


def _code(preview: str) -> str:
    return re.search(r"confirm ([0-9a-f]+)", preview).group(1)


def test_review_from_one_slack_workspace_cannot_be_confirmed_from_another(store):
    from cron.jobs import load_jobs
    from hermes_cli.suggestions_cmd import handle_suggestions_command

    rec = _suggest(store)
    preview = handle_suggestions_command(f"accept {rec['id']}", origin=_slack("T111"), surface="gateway")
    code = _code(preview)

    refused = handle_suggestions_command(
        f"accept {rec['id']} confirm {code}", origin=_slack("T222"), surface="gateway")
    assert "Nothing was scheduled" in refused and load_jobs() == []

    done = handle_suggestions_command(
        f"accept {rec['id']} confirm {code}", origin=_slack("T111"), surface="gateway")
    assert done.startswith("Scheduled") and [j["origin"]["scope_id"] for j in load_jobs()] == ["T111"]


def test_in_channel_review_names_the_channel_delivery_posts_to(store):
    from cron.scheduler_delivery import _resolve_delivery_targets
    from hermes_cli.suggestions_cmd import handle_suggestions_command

    rec = _suggest(store)
    origin = _slack("T111")
    preview = handle_suggestions_command(f"accept {rec['id']}", origin=origin, surface="gateway")

    # The resolver alone still carries the origin thread; the in_channel surface posts flat.
    assert [t["thread_id"] for t in _resolve_delivery_targets({**rec["job_spec"], "origin": origin})] == [
        "1700000000.000100"]
    assert "Recipient: slack:C0SAME\n" in preview + "\n" and "(thread" not in preview
    assert store.job_review(rec, origin=origin)["targets"] == [
        {"platform": "slack", "chat_id": "C0SAME", "thread_id": None, "scope_id": "T111"}]
