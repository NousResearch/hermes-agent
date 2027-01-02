"""The dashboard's main model slot rejects what ``switch_model`` rejects.

``POST /api/model/set`` used to accept any string, so a model no catalog knew was written to config.yaml and only
failed at inference time.
"""

from __future__ import annotations

import pytest

from hermes_cli.model_switch import ModelSwitchResult


def test_dashboard_rejects_what_switch_model_rejects(monkeypatch):
    from fastapi import HTTPException
    from hermes_cli.web_server_config import _apply_model_assignment_sync

    rejected = ModelSwitchResult(success=False, error_message="Unknown provider 'notaprovider'.")
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **_kw: rejected)
    with pytest.raises(HTTPException) as exc:
        _apply_model_assignment_sync("main", "notaprovider", "whatever", "", "")
    assert exc.value.status_code == 400 and "Unknown provider" in exc.value.detail
