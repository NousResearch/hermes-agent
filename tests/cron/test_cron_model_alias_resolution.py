"""A cron job's model may be an alias (#126655): the run takes the alias's model, endpoint and key as one route."""

import json

import pytest

ANTHROPIC_KEY = "sk-ant-synthetic-vendor-key"
CONFIG = {
    "model": {"default": "main-model", "provider": "anthropic"},
    "model_aliases": {
        "corp": {"model": "corp-model", "provider": "anthropic", "base_url": "https://gw.corp.example/v1",
                 "key_env": "CORP_GW_KEY"},
        "keyless": {"model": "corp-model", "provider": "anthropic", "base_url": "https://gw.corp.example/v1"},
        "opus": {"model": "claude-opus-5-5", "provider": "anthropic"},
    },
}


@pytest.fixture
def home(monkeypatch):
    from hermes_constants import get_hermes_home
    monkeypatch.setenv("ANTHROPIC_API_KEY", ANTHROPIC_KEY)
    monkeypatch.setenv("CORP_GW_KEY", "corp-key")
    for name in ("HERMES_MODEL", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    return get_hermes_home()


def _route(home, job, **cron):
    from cron.scheduler import _load_cron_job_config, _resolve_job_runtime
    (home / "config.yaml").write_text(json.dumps({**CONFIG, "cron": cron}))
    runtime, model = _resolve_job_runtime(job, "j", _load_cron_job_config(job, "j", "j"))
    return model, runtime["base_url"], runtime["api_key"]


def test_alias_route_never_pairs_its_endpoint_with_another_providers_key(home):
    corp = ("corp-model", "https://gw.corp.example/v1")
    assert _route(home, {"model": "corp"}) == (*corp, "corp-key")
    assert _route(home, {}, model="corp") == (*corp, "corp-key")
    assert _route(home, {"model": "corp"}, model_provider="anthropic") == (*corp, "corp-key")
    model, url, key = _route(home, {"model": "keyless"})
    assert (model, url) == corp and key != ANTHROPIC_KEY

    # ``--pin`` on a main model that is an alias keeps the whole route, never the default provider beside it.
    from cron.jobs_model_pin import _main_model_pin
    (home / "config.yaml").write_text(json.dumps({**CONFIG, "model": {"default": "corp", "provider": "anthropic"}}))
    assert _main_model_pin() == (None, "corp")

    # A provider written beside the name keeps its own endpoint and key; the alias gives only the model.
    for job, cron in (({"model": "corp", "provider": "anthropic"}, {}),
                      ({}, {"model": "corp", "model_provider": "anthropic"}),
                      ({"model": "opus"}, {})):
        model, url, key = _route(home, job, **cron)
        assert model == ("claude-opus-5-5" if job.get("model") == "opus" else "corp-model")
        assert "api.anthropic.com" in url and key == ANTHROPIC_KEY


def test_short_name_expands_when_saved_and_an_ambiguous_one_is_refused(home, monkeypatch):
    import hermes_cli.model_switch as ms
    from cron import jobs
    from tools.cronjob_tools import cronjob

    (home / "config.yaml").write_text(json.dumps(CONFIG))
    catalogs = {"testprov": ["kimi-k2.5"], "twoprov": ["kimi-k2.5", "kimi-k2.6"]}
    monkeypatch.setattr(ms, "list_provider_models", lambda provider, **_kw: list(catalogs.get(provider, [])))

    created = json.loads(cronjob(action="create", prompt="p", schedule="every 1h", model="kimi", provider="testprov"))
    assert created["success"], created
    assert jobs.get_job(created["job_id"])["model"] == "kimi-k2.5"

    edit = json.loads(cronjob(action="update", job_id=created["job_id"], model="kimi", provider="twoprov"))
    assert not edit["success"] and "kimi-k2.5" in edit["error"] and "kimi-k2.6" in edit["error"]
    assert jobs.get_job(created["job_id"])["provider"] == "testprov"

    # No configured provider: judged on the one the run would auto-detect (here from ANTHROPIC_API_KEY).
    (home / "config.yaml").write_text(json.dumps({"model": {"provider": "auto"}}))
    auto = json.loads(cronjob(action="create", prompt="p", schedule="every 1h", model="sonnet"))
    assert not auto["success"] and "models on anthropic" in auto["error"]
    (home / "config.yaml").write_text(json.dumps(CONFIG))

    # A user alias keeps its name on the job, even when it shadows a built-in short name.
    alias = json.loads(cronjob(action="create", prompt="p", schedule="every 1h", model="opus"))
    assert jobs.get_job(alias["job_id"])["model"] == "opus"
