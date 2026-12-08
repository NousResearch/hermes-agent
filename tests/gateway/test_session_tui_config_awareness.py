"""The shared owner's ``config.set`` serves the Desktop Awareness panel's settings.

On the canonical gateway the owner answers ``config.set`` itself, so the panel's quiet hours, daily
cap and digest time must land in the OWNING profile's config.yaml, validated like the runtime reader,
and a moved digest time must move that profile's existing digest job (never a second one).
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
import hermes_yaml as yaml
from persistence.core.errors import AuthorityRefusal

from gateway.session_tui_config import _set_awareness


@pytest.fixture
def home(tmp_path):
    home = tmp_path / "profiles" / "worker"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("model:\n  default: test\n")
    return home


def _connection(home: Path):
    return SimpleNamespace(authority=SimpleNamespace(profile_id=str(home)))


def _awareness(home: Path) -> dict:
    return (yaml.safe_load((home / "config.yaml").read_text()) or {}).get("awareness") or {}


def test_panel_settings_land_in_the_owning_profile_normalised(home):
    assert _set_awareness(_connection(home), "awareness.quiet_hours.start", "7:05") == {"value": "07:05"}
    assert _set_awareness(_connection(home), "awareness.max_wakes_per_day", "3") == {"value": "3"}
    assert _awareness(home) == {"quiet_hours": {"start": "07:05"}, "max_wakes_per_day": 3}


@pytest.mark.parametrize(("key", "value"), [("awareness.digest_at", "24:00"), ("awareness.max_wakes_per_day", "-1"),
                                            ("awareness.max_wakes_per_day", "lots")])
def test_a_value_the_reader_would_ignore_is_refused_and_not_written(home, key, value):
    before = (home / "config.yaml").read_text()
    with pytest.raises(AuthorityRefusal) as refused:
        _set_awareness(_connection(home), key, value)
    assert refused.value.reason == "invalid_params"
    assert (home / "config.yaml").read_text() == before


def test_moving_the_digest_time_moves_the_profiles_digest_job(home):
    from cron.jobs import list_jobs
    from gateway.run import _profile_runtime_scope
    from hermes_cli.connectors_cmd import set_account_watch

    with _profile_runtime_scope(home):
        set_account_watch("mcp:mailfeed", True)  # creates the Awareness + digest jobs

    _set_awareness(_connection(home), "awareness.digest_at", "09:30")

    with _profile_runtime_scope(home):
        digests = [job for job in list_jobs(include_disabled=True) if job["name"] == "Awareness digest"]
    assert [job["schedule"]["expr"] for job in digests] == ["30 9 * * *"]
