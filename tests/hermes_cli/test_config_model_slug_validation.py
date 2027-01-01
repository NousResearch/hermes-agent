"""Tests for write-time model-slug validation (#97656).

``set_config_value`` consults the target provider's cached catalog (outside the
config edit lock) when a model-routing leaf key (``model`` / ``model.default``,
``delegation.model``, ``auxiliary.<task>.model``) is written. These tests pin:
- warn + close-match suggestions for absent slugs;
- interactive confirmation (yes writes, no/EOF/KeyboardInterrupt aborts before
  entering ``edit_for_config_set`` and leaves ``config.yaml`` untouched);
- non-TTY and ``--force`` warn and proceed;
- direct-endpoint (``base_url``) and ``auto``/custom/empty skips assert the
  catalog fetcher is NOT called (never relying on swallowed exceptions);
- ``hermes_constants.openrouter_variant_base`` handling (OpenRouter only);
- canonical-provider-prefixed slug matching;
- provider-set sibling recheck runs outside the edit lock using ``value``.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import hermes_yaml as yaml
import pytest

from hermes_cli import config as cfg_mod
from hermes_cli.config import set_config_value
from hermes_cli.config_model_slug import _is_interactive

_OPENROUTER_CATALOG = [
    "upstage/solar-pro4",
    "anthropic/claude-sonnet-4",
    "openai/gpt-4o",
    "google/gemini-2.5-pro",
]


@pytest.fixture(autouse=True)
def _isolated_hermes_home(tmp_path):
    """Point HERMES_HOME at a temp dir so tests never touch real config."""
    (tmp_path / ".env").touch()
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        yield tmp_path


def _write_config(tmp_path, data: dict) -> None:
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def _read_config(tmp_path) -> str:
    p = tmp_path / "config.yaml"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _read_yaml(tmp_path) -> dict:
    raw = _read_config(tmp_path)
    return yaml.safe_load(raw) or {} if raw else {}


def _all_output(capsys) -> str:
    cap = capsys.readouterr()
    return cap.out + cap.err


def _tty_pair():
    class _FakeTTY:
        def isatty(self) -> bool:
            return True

        def write(self, s: str) -> int:
            return len(s)

        def flush(self) -> None:
            pass

    return _FakeTTY(), _FakeTTY()


class TestKnownAndUnknownSlugs:
    def test_valid_slug_writes_without_warning(self, _isolated_hermes_home, capsys):
        _write_config(_isolated_hermes_home, {"delegation": {"provider": "openrouter"}})
        with patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG):
            set_config_value("delegation.model", "upstage/solar-pro4")
        assert "not in provider" not in _all_output(capsys)
        assert _read_yaml(_isolated_hermes_home)["delegation"]["model"] == "upstage/solar-pro4"

    def test_valid_slug_case_insensitive(self, _isolated_hermes_home, capsys):
        _write_config(_isolated_hermes_home, {"delegation": {"provider": "openrouter"}})
        with patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG):
            set_config_value("delegation.model", "Upstage/Solar-Pro4")
        assert "not in provider" not in _all_output(capsys)
        assert _read_yaml(_isolated_hermes_home)["delegation"]["model"] == "Upstage/Solar-Pro4"

    def test_canonical_provider_prefix_matches(self, _isolated_hermes_home, capsys):
        _write_config(_isolated_hermes_home, {"delegation": {"provider": "openrouter"}})
        with patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG):
            set_config_value("delegation.model", "openrouter/upstage/solar-pro4")
        assert "not in provider" not in _all_output(capsys)
        assert _read_yaml(_isolated_hermes_home)["delegation"]["model"] == "openrouter/upstage/solar-pro4"

    def test_typo_warns_with_suggestion_and_writes_non_tty(self, _isolated_hermes_home, capsys):
        _write_config(_isolated_hermes_home, {"delegation": {"provider": "openrouter"}})
        with patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG):
            set_config_value("delegation.model", "upstage/solar-pro-4")
        err = capsys.readouterr().err
        assert "not in provider" in err
        assert "upstage/solar-pro4" in err
        assert _read_yaml(_isolated_hermes_home)["delegation"]["model"] == "upstage/solar-pro-4"

    def test_force_skips_prompt_and_writes(self, _isolated_hermes_home, capsys, monkeypatch):
        _write_config(_isolated_hermes_home, {"delegation": {"provider": "openrouter"}})
        tin, tout = _tty_pair()
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdin", tin)
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdout", tout)
        with (
            patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG),
            patch("builtins.input", side_effect=AssertionError("prompt should not run with --force")),
        ):
            set_config_value("delegation.model", "upstage/solar-pro-4", force=True)
        assert "not in provider" in capsys.readouterr().err
        assert _read_yaml(_isolated_hermes_home)["delegation"]["model"] == "upstage/solar-pro-4"


class TestInteractiveConfirmation:
    def test_decline_aborts_before_edit_lock_and_preserves_file(
        self, _isolated_hermes_home, capsys, monkeypatch
    ):
        _write_config(
            _isolated_hermes_home,
            {"delegation": {"provider": "openrouter", "model": "upstage/solar-pro4"}},
        )
        before = _read_config(_isolated_hermes_home)
        tin, tout = _tty_pair()
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdin", tin)
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdout", tout)

        entered_lock = False

        @contextmanager
        def spy_lock(*args, **kwargs):
            nonlocal entered_lock
            entered_lock = True
            yield {}

        with (
            patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG),
            patch("builtins.input", return_value="n"),
            patch.object(cfg_mod, "edit_for_config_set", spy_lock),
            pytest.raises(SystemExit) as exc,
        ):
            set_config_value("delegation.model", "upstage/solar-pro-4")

        assert exc.value.code == 1
        assert entered_lock is False
        assert _read_config(_isolated_hermes_home) == before
        assert "Aborted" in capsys.readouterr().err

    def test_eof_at_confirmation_aborts_and_preserves_previous_config(
        self, _isolated_hermes_home, capsys, monkeypatch
    ):
        _write_config(
            _isolated_hermes_home,
            {"delegation": {"provider": "openrouter", "model": "upstage/solar-pro4"}},
        )
        before = _read_config(_isolated_hermes_home)
        tin, tout = _tty_pair()
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdin", tin)
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdout", tout)

        with (
            patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG),
            patch("builtins.input", side_effect=EOFError),
            pytest.raises(SystemExit) as exc,
        ):
            set_config_value("delegation.model", "upstage/solar-pro-4")

        assert exc.value.code == 1
        assert _read_config(_isolated_hermes_home) == before
        assert "Aborted" in capsys.readouterr().err

    def test_keyboard_interrupt_at_confirmation_aborts(
        self, _isolated_hermes_home, monkeypatch
    ):
        _write_config(
            _isolated_hermes_home,
            {"delegation": {"provider": "openrouter", "model": "upstage/solar-pro4"}},
        )
        before = _read_config(_isolated_hermes_home)
        tin, tout = _tty_pair()
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdin", tin)
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdout", tout)

        with (
            patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG),
            patch("builtins.input", side_effect=KeyboardInterrupt),
            pytest.raises(SystemExit) as exc,
        ):
            set_config_value("delegation.model", "upstage/solar-pro-4")

        assert exc.value.code == 1
        assert _read_config(_isolated_hermes_home) == before

    def test_yes_writes_value(self, _isolated_hermes_home, monkeypatch):
        _write_config(_isolated_hermes_home, {"delegation": {"provider": "openrouter"}})
        tin, tout = _tty_pair()
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdin", tin)
        monkeypatch.setattr("hermes_cli.config_model_slug.sys.stdout", tout)

        with (
            patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG),
            patch("builtins.input", return_value="yes"),
        ):
            set_config_value("delegation.model", "upstage/solar-pro-4")

        assert _read_yaml(_isolated_hermes_home)["delegation"]["model"] == "upstage/solar-pro-4"


class TestDirectEndpointAndAutoSkips:
    def test_delegation_base_url_with_empty_provider_skips_parent_catalog(
        self, _isolated_hermes_home, capsys
    ):
        _write_config(
            _isolated_hermes_home,
            {
                "model": {"provider": "openrouter", "default": "upstage/solar-pro4"},
                "delegation": {"provider": "", "base_url": "http://localhost:8000/v1"},
            },
        )
        with patch("hermes_cli.models.cached_provider_model_ids") as mock_catalog:
            set_config_value("delegation.model", "local-finetune-v3")
        mock_catalog.assert_not_called()
        assert "not in provider" not in _all_output(capsys)
        assert _read_yaml(_isolated_hermes_home)["delegation"]["model"] == "local-finetune-v3"

    def test_delegation_inherits_parent_provider_when_no_base_url(
        self, _isolated_hermes_home, capsys
    ):
        _write_config(
            _isolated_hermes_home,
            {"model": {"provider": "openrouter", "default": "upstage/solar-pro4"}},
        )
        with patch(
            "hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG
        ) as mock_catalog:
            set_config_value("delegation.model", "totally-fake-model-xyz")
        mock_catalog.assert_called_once_with("openrouter")
        assert "not in provider" in capsys.readouterr().err

    def test_model_custom_base_url_skips_catalog(self, _isolated_hermes_home, capsys):
        _write_config(
            _isolated_hermes_home,
            {"model": {"provider": "openrouter", "base_url": "https://my-proxy.internal/v1"}},
        )
        with patch("hermes_cli.models.cached_provider_model_ids") as mock_catalog:
            set_config_value("model.default", "endpoint-local-model")
        mock_catalog.assert_not_called()
        assert "not in provider" not in _all_output(capsys)
        assert _read_yaml(_isolated_hermes_home)["model"]["default"] == "endpoint-local-model"

    def test_auxiliary_base_url_skips_catalog(self, _isolated_hermes_home, capsys):
        _write_config(
            _isolated_hermes_home,
            {
                "model": {"provider": "openrouter"},
                "auxiliary": {
                    "vision": {"provider": "openrouter", "base_url": "http://localhost:9000/v1"}
                },
            },
        )
        with patch("hermes_cli.models.cached_provider_model_ids") as mock_catalog:
            set_config_value("auxiliary.vision.model", "local-vl-model")
        mock_catalog.assert_not_called()
        assert "not in provider" not in _all_output(capsys)

    @pytest.mark.parametrize("prov", ["", "auto", "custom", "local", "custom:my-srv"])
    def test_auxiliary_auto_or_custom_provider_skips_catalog(
        self, _isolated_hermes_home, capsys, prov
    ):
        _write_config(
            _isolated_hermes_home,
            {
                "model": {"provider": "openrouter"},
                "auxiliary": {"compression": {"provider": prov}},
            },
        )
        with patch("hermes_cli.models.cached_provider_model_ids") as mock_catalog:
            set_config_value("auxiliary.compression.model", "anything-here")
        mock_catalog.assert_not_called()
        assert "not in provider" not in _all_output(capsys)

    def test_auxiliary_named_provider_validates(self, _isolated_hermes_home, capsys):
        _write_config(
            _isolated_hermes_home,
            {"auxiliary": {"compression": {"provider": "openrouter"}}},
        )
        with patch(
            "hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG
        ) as mock_catalog:
            set_config_value("auxiliary.compression.model", "nope/missing-model")
        mock_catalog.assert_called_once_with("openrouter")
        assert "not in provider" in capsys.readouterr().err

    def test_empty_catalog_and_lookup_error_fail_open(self, _isolated_hermes_home, capsys):
        _write_config(_isolated_hermes_home, {"delegation": {"provider": "openrouter"}})
        with patch("hermes_cli.models.cached_provider_model_ids", return_value=[]):
            set_config_value("delegation.model", "upstage/solar-pro-4")
        assert "not in provider" not in _all_output(capsys)

        with patch("hermes_cli.models.cached_provider_model_ids", side_effect=RuntimeError("boom")):
            set_config_value("delegation.model", "another-model")
        assert "not in provider" not in _all_output(capsys)
        assert _read_yaml(_isolated_hermes_home)["delegation"]["model"] == "another-model"


class TestOpenRouterVariantHandling:
    def test_openrouter_variant_matches_base_via_hermes_constants(
        self, _isolated_hermes_home, capsys
    ):
        _write_config(_isolated_hermes_home, {"delegation": {"provider": "openrouter"}})
        with patch("hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG):
            set_config_value("delegation.model", "upstage/solar-pro4:nitro")
        assert "not in provider" not in _all_output(capsys)
        assert _read_yaml(_isolated_hermes_home)["delegation"]["model"] == "upstage/solar-pro4:nitro"

    def test_variant_not_broadened_for_other_provider(self, _isolated_hermes_home, capsys):
        _write_config(_isolated_hermes_home, {"delegation": {"provider": "anthropic"}})
        with patch(
            "hermes_cli.models.cached_provider_model_ids",
            return_value=["upstage/solar-pro4", "anthropic/claude-sonnet-4"],
        ):
            set_config_value("delegation.model", "upstage/solar-pro4:nitro")
        assert "not in provider" in capsys.readouterr().err


class TestProviderSetFollowupAndLocking:
    def test_set_delegation_provider_revalidates_sibling_model(
        self, _isolated_hermes_home, capsys
    ):
        _write_config(_isolated_hermes_home, {"delegation": {"model": "totally-fake-model-xyz"}})
        with patch(
            "hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG
        ) as mock_catalog:
            set_config_value("delegation.provider", "openrouter")
        mock_catalog.assert_called_once_with("openrouter")
        assert "not in provider" in capsys.readouterr().err
        assert _read_yaml(_isolated_hermes_home)["delegation"]["provider"] == "openrouter"

    def test_set_model_provider_revalidates_model_default(self, _isolated_hermes_home, capsys):
        _write_config(_isolated_hermes_home, {"model": {"default": "totally-fake-model-xyz"}})
        with patch(
            "hermes_cli.models.cached_provider_model_ids", return_value=_OPENROUTER_CATALOG
        ) as mock_catalog:
            set_config_value("model.provider", "openrouter")
        mock_catalog.assert_called_once_with("openrouter")
        assert "not in provider" in capsys.readouterr().err
        assert _read_yaml(_isolated_hermes_home)["model"]["provider"] == "openrouter"

    def test_set_provider_skips_recheck_when_custom_base_url_remains(
        self, _isolated_hermes_home, capsys
    ):
        _write_config(
            _isolated_hermes_home,
            {
                "delegation": {
                    "model": "endpoint-local-model",
                    "base_url": "https://my-proxy.internal/v1",
                }
            },
        )
        with patch("hermes_cli.models.cached_provider_model_ids") as mock_catalog:
            set_config_value("delegation.provider", "openrouter")
        mock_catalog.assert_not_called()
        assert "not in provider" not in _all_output(capsys)

    def test_validation_and_followup_run_outside_edit_lock(
        self, _isolated_hermes_home
    ):
        _write_config(
            _isolated_hermes_home,
            {"delegation": {"provider": "openrouter", "model": "totally-fake-model-xyz"}},
        )
        lock_active = False
        observed: list[bool] = []
        orig_edit = cfg_mod.edit_for_config_set

        @contextmanager
        def tracking_edit(*args, **kwargs):
            nonlocal lock_active
            lock_active = True
            try:
                with orig_edit(*args, **kwargs) as doc:
                    yield doc
            finally:
                lock_active = False

        def fake_catalog(provider):
            observed.append(lock_active)
            return list(_OPENROUTER_CATALOG)

        with (
            patch.object(cfg_mod, "edit_for_config_set", tracking_edit),
            patch("hermes_cli.models.cached_provider_model_ids", side_effect=fake_catalog),
        ):
            set_config_value("delegation.model", "upstage/solar-pro-4")
            set_config_value("delegation.provider", "openrouter")

        assert observed == [False, False]

    def test_set_structured_model_dict_skips_slug_check(self, _isolated_hermes_home):
        with patch("hermes_cli.models.cached_provider_model_ids") as mock_catalog:
            set_config_value("model", "{default: foo, provider: custom}")
        mock_catalog.assert_not_called()


class TestIsInteractive:
    def test_requires_both_stdin_and_stdout_tty(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config_model_slug.sys.stdin", SimpleNamespace(isatty=lambda: True)
        )
        monkeypatch.setattr(
            "hermes_cli.config_model_slug.sys.stdout", SimpleNamespace(isatty=lambda: False)
        )
        assert _is_interactive() is False
        monkeypatch.setattr(
            "hermes_cli.config_model_slug.sys.stdout", SimpleNamespace(isatty=lambda: True)
        )
        assert _is_interactive() is True
