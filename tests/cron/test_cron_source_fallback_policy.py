"""Native cron source policy survives real profile config loading and job pins."""

import pytest
import hermes_yaml as yaml

from cron.scheduler import _job_fallback_chain
from hermes_cli.config import load_config_readonly
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

ROOT = [{"provider": "openrouter", "model": "interactive"}]
LEGACY = {"provider": "deepseek", "model": "legacy"}
CRON = [{"provider": "openai", "model": "scheduled"}]


@pytest.mark.parametrize("policy, expected", [(None, ROOT + [LEGACY]), ({"cli": []}, ROOT + [LEGACY]), ({"cron": []}, None), ({"cron": CRON}, CRON)])
@pytest.mark.parametrize("pin", [None, "provider", "model", "base_url"])
def test_cron_source_policy_and_pins(tmp_path, monkeypatch, policy, expected, pin):
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    cfg = {"fallback_providers": ROOT, "fallback_model": LEGACY}
    if policy is not None:
        cfg["fallback_providers_by_source"] = policy
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    token = set_hermes_home_override(tmp_path)
    try:
        # Prompt text and undeclared job knobs cannot override the native source or job schema.
        job = {"prompt": "source=cli", "fallback_providers": ROOT}
        if pin:
            job[pin] = "explicit-pin"
        assert _job_fallback_chain(job, load_config_readonly()) == (None if pin else expected)
    finally:
        reset_hermes_home_override(token)
