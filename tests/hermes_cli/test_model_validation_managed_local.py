"""Tests for the managed llama.cpp runtime branch in /model validation (#115237)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from hermes_cli.models_validate import validate_requested_model


def _validate(model, staged=("Qwen3-4B-Q4_K_M",), live=("other-model",), **kw):
    """validate against a managed-local world: staged files on disk + a live listing that
    (spawn-only as it is) hasn't learned the new file yet."""
    with (
        patch("hermes_cli.models.fetch_api_models", return_value=list(live)),
        patch(
            "hermes_cli.models.probe_api_models",
            return_value={
                "models": list(live),
                "probed_url": "http://127.0.0.1:18434/v1/models",
                "resolved_base_url": "http://127.0.0.1:18434/v1",
                "suggested_base_url": None,
                "used_fallback": False,
            },
        ),
        patch(
            "hermes_cli.local_runtime.bootstrap.staged_model_ids",
            return_value=list(staged),
        ),
    ):
        return validate_requested_model(
            model, "llamacpp", base_url="http://127.0.0.1:18434/v1", **kw
        )


class TestManagedLocalValidation:
    @pytest.mark.parametrize("declared", [False, True])
    def test_refused_preset_cannot_replace_the_default(
        self, tmp_path, monkeypatch, declared
    ):
        from fastapi import HTTPException

        from hermes_cli.config import load_config, save_config
        from hermes_cli.local_runtime import binaries, bootstrap, endpoint, presets
        from hermes_cli.web_server_config import _apply_model_assignment_sync

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        url = "http://127.0.0.1:18434/v1"
        monkeypatch.setattr(
            endpoint, "_state_endpoint", lambda: {"base_url": url, "api_key": ""}
        )
        model = "Large-Q4"
        config = load_config()
        config["model"] = {"provider": "openrouter", "default": "previous"}
        if declared:
            config["providers"] = {"llamacpp": {"models": {model: {}}}}
        save_config(config)
        before = (tmp_path / "config.yaml").read_bytes()
        gguf = bootstrap.models_dir() / f"{model}.gguf"
        gguf.parent.mkdir(parents=True, exist_ok=True)
        gguf.touch()
        reason = "needs ~8.4 GiB at the 64K floor but only ~6.5 GiB of VRAM+RAM are available"
        presets.write_presets(
            [presets.PresetEntry(model, 0, False, refusal=f"{gguf}: {reason}")],
            binaries.runtimes_root() / "presets.ini",
        )

        with pytest.raises(HTTPException) as exc:
            _apply_model_assignment_sync("main", "llamacpp", model, "", "")
        assert exc.value.status_code == 400
        assert reason in exc.value.detail and str(gguf) not in exc.value.detail
        assert (tmp_path / "config.yaml").read_bytes() == before

    def test_refusal_follows_the_staged_id_only_on_the_managed_server(
        self, monkeypatch
    ):
        from hermes_cli.local_runtime import endpoint, presets

        model = "Small-Q4"
        entry = presets.PresetEntry(model, 0, False, refusal="needs more memory")
        monkeypatch.setattr(presets, "read_preset_decisions", lambda: {model: entry})
        monkeypatch.setattr(
            endpoint,
            "_state_endpoint",
            lambda: {"base_url": "http://127.0.0.1:18434/v1"},
        )
        result = _validate(model.lower(), staged=[model])
        assert not result["accepted"] and not result["persist"]
        assert "needs more memory" in result["message"]

        monkeypatch.setattr(endpoint, "_state_endpoint", lambda: None)
        assert _validate(model, staged=[model], live=[model])["accepted"]

    def test_staged_but_not_live_accepted(self):
        """The Use button's exact case: downloaded, not yet in the spawn-only live listing."""
        result = _validate("Qwen3-4B-Q4_K_M")
        assert (result["accepted"], result["persist"], result["recognized"]) == (
            True,
            True,
            True,
        )

    def test_not_staged_and_not_live_still_rejected(self):
        result = _validate("Llama-4-90B-Q4_K_M", staged=())
        assert result["accepted"] is False
