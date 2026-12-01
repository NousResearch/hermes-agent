"""Startup config attestation prevents worker-side routing drift."""

import json
from pathlib import Path

import pytest

from agent.worker_config_attestation import (
    WorkerConfigDriftError,
    verify_and_log_frozen_worker_config,
    verify_and_log_worker_config,
)

CONFIG_FIXTURE = Path(__file__).parents[1] / "fixtures" / "worker_config_attestation.yaml"


def test_attestation_emits_resolved_route_and_accepts_safe_config():
    config_path = CONFIG_FIXTURE
    events = []

    attestation = verify_and_log_worker_config(
        "saint",
        config_path,
        {
            "provider": "ollama-cloud",
            "model": "deepseek-v4.1-flash",
            "compression_model": "deepseek-v4.1-flash",
            "verify_on_stop": True,
        },
        emit=events.append,
    )

    assert attestation["profile"] == "saint"
    assert attestation["config_path"] == str(config_path.resolve())
    assert attestation["verify_on_stop"] is True
    assert json.loads(events[0])["main_model"] == "deepseek-v4.1-flash"


@pytest.mark.parametrize(
    ("resolved_cfg", "message"),
    [
        (
            {
                "provider": "local",
                "model": "gemma3:4b",
                "compression_model": "deepseek-v4.1-flash",
                "verify_on_stop": True,
            },
            "banned model",
        ),
        (
            {
                "provider": "ollama-cloud",
                "model": "deepseek-v4.1-flash",
                "compression_model": "gpt-6-luna",
                "verify_on_stop": True,
            },
            "banned model",
        ),
        (
            {
                "provider": "ollama-cloud",
                "model": "deepseek-v4.1-flash",
                "compression_model": "deepseek-v4.1-flash",
                "verify_on_stop": False,
            },
            "verify_on_stop=False",
        ),
    ],
)
def test_attestation_refuses_drift(resolved_cfg, message):
    with pytest.raises(WorkerConfigDriftError, match=message):
        verify_and_log_worker_config("worker", CONFIG_FIXTURE, resolved_cfg, emit=lambda _: None)


def test_frozen_policy_attestation_uses_route_hash_and_same_gate(tmp_path):
    events = []
    attestation = verify_and_log_frozen_worker_config(
        "safe-worker",
        tmp_path / "missing-config.yaml",
        {
            "provider": "ollama-cloud",
            "model": "deepseek-v4.1-flash",
            "compression_model": "deepseek-v4.1-flash",
            "verify_on_stop": True,
        },
        emit=events.append,
    )

    assert attestation["config_source"] == "frozen_policy"
    assert len(attestation["config_sha256_12"]) == 12
    assert json.loads(events[0])["profile"] == "safe-worker"

