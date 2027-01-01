"""GET /api/env says which providers have a key from ``hermes auth add`` (auth.json, not ``.env``) (#181184)."""

from fastapi.testclient import TestClient

from hermes_cli.auth import write_credential_pool
from hermes_cli.web_server import _SESSION_TOKEN, app

SECRET = "sk-or-pool-secret-value"


def test_only_an_added_api_key_marks_its_provider_and_the_key_stays_private(hermes_home):
    def entry(**changes):
        return {"id": "abc123", "label": "mine", "auth_type": "api_key", "priority": 0, "source": "manual",
                "access_token": SECRET, **changes}

    write_credential_pool("openrouter", [entry()])
    write_credential_pool("deepseek", [entry(source="env:DEEPSEEK_API_KEY")])
    write_credential_pool("xai", [entry(auth_type="oauth")])
    write_credential_pool("zai", [entry(last_status="dead")])

    response = TestClient(app).get("/api/env", headers={"X-Hermes-Session-Token": _SESSION_TOKEN})

    assert SECRET not in response.text
    marked = {name for name, row in response.json().items() if row["in_credential_pool"]}
    assert marked == {"OPENROUTER_API_KEY"}
    assert response.json()["OPENROUTER_API_KEY"]["is_set"] is False
