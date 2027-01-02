"""The "Schedule this job?" card speaks the person's display language, not only its title (#181067)."""

import json
import re

import pytest

from tests.tools.cronjob_approval_support import (
    _CREATE,
    _asking,
    _existing_job,
    _in_turn,
    _user_said,
    cron_store_env,
)
from tools.registry import registry


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_LANGUAGE", "zh")
    yield from cron_store_env(tmp_path, monkeypatch)


def _english_left(card, *data):
    """Latin words on the card that are not the job's own data, a tool name or a time zone."""
    for text in (_CREATE["prompt"], *data):
        card = card.replace(text, "")
    return set(re.findall(r"[A-Za-z]{2,}", card)) - {"Water", "Hermes", "MCP", "UTC"}


def test_a_suggested_jobs_card_is_translated(cron_store, monkeypatch):
    asked = _asking(monkeypatch, "once")
    assert _in_turn({**_CREATE})[0]["proposed"] is True
    card = asked[0][1]
    assert card.startswith('安排 "Water" (每天 08:00，首次运行 ')
    assert "共运行 3 次" in card and "原因：这是 Hermes 的建议" in card
    assert not _english_left(card)


def test_an_outward_jobs_card_is_translated_and_still_hides_nothing(cron_store, monkeypatch):
    asked = _asking(monkeypatch, "once")
    with _user_said("每天早上发布摘要"):
        registry.dispatch("cronjob_manage", {**_CREATE, "deliver": "slack:#eng", "monitor": "https://example.com/price"})
    card = asked[0][1]
    assert "原因：你说过“每天早上发布摘要”" in card
    assert "每次都会询问：" in card and "它会发布到：slack:#eng" in card and "https://example.com/price" in card
    assert not _english_left(card, "slack:#eng", "https://example.com/price")


def test_a_shared_card_translates_every_row(cron_store, monkeypatch):
    asked = _asking(monkeypatch, "once")
    _in_turn({**_CREATE}, {**_CREATE, "schedule": "in 3h", "repeat": None})
    assert asked[0][1].startswith("安排以下 2 个任务：\n1. ") and "仅一次，" in asked[0][1]
    assert not _english_left(asked[0][1])


@pytest.mark.parametrize("schedule, shown", [
    ("0 9 * * 1", "每周一 09:00"), ("every 2h", "每隔 2h"),
    ("*/7 9-17 * * 1-5", "*/7 9-17 * * 1-5"),  # no plain cadence: as written, never guessed at
])
def test_a_schedule_is_worded_from_what_will_run(cron_store, monkeypatch, schedule, shown):
    asked = _asking(monkeypatch, "once")
    _in_turn({**_CREATE, "schedule": schedule})
    assert f"({shown}，" in asked[0][1]


def test_the_review_reads_english_and_the_person_their_language(cron_store, monkeypatch):
    from approval import smart
    reviewed = []
    monkeypatch.setattr(smart, "smart_job_review", lambda _msg, job: reviewed.append(job) or "approve")
    _asking(monkeypatch, "deny")
    with _user_said("每天早上提醒我喝水"):
        result = json.loads(registry.dispatch("cronjob_manage", dict(_CREATE)))
    job = cron_store.load_jobs()[0]
    assert "every day at 8am" in reviewed[0] and "only looks things up, never acts" in reviewed[0]
    assert result["tell_user"].startswith("已安排“Water”（每天 08:00")
    assert result["tell_user"].endswith(f"撤销：/cron remove {job['id']}")


def test_the_edit_card_stays_in_one_language(cron_store, monkeypatch):
    """Its labels are English, so the parts it shares with the create card are too: never half and half."""
    job = _existing_job(cron_store)
    asked = _asking(monkeypatch, "once")
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"], "deliver": "slack:#eng", "script": None,
                                         "schedule": "every day at 9am"})
    assert asked[0][1].startswith('Change "Water": ') and "Why: Hermes suggested it" in asked[0][1]
    assert not re.search(r"[\u4e00-\u9fff]", asked[0][1])
