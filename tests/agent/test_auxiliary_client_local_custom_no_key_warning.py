"""Tests for named custom provider placeholder api_key logging (#176050).

Auth-free local/private endpoints (loopback, RFC 1918, RFC 4193, RFC 6598 CGNAT,
``.localhost``, ``.local``) that do not declare a key source are expected to use
``no-key-required``, so logging a ``WARNING`` on every auxiliary call floods the
gateway journal. Demote that expected path to ``DEBUG`` and deduplicate both the
``DEBUG`` and routable/declared-key ``WARNING`` paths per profile/provider/base URL.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

import agent.auxiliary_client as ac
import agent.auxiliary_custom_credentials as acc
import hermes_yaml as yaml
from agent.auxiliary_client import resolve_provider_client


def _write_named_custom_home(home, *, name: str, slug: str, base_url: str, extra: dict | None = None) -> None:
    home.mkdir(parents=True, exist_ok=True)
    entry = {"name": name, "base_url": base_url, "model": "local-model"}
    if extra:
        entry.update(extra)
    (home / "config.yaml").write_text(
        yaml.safe_dump({"providers": {slug: entry}}),
        encoding="utf-8",
    )


class TestNamedCustomPlaceholderKeyLogging:
    def setup_method(self):
        acc._LOGGED_PLACEHOLDER_CUSTOM_KEY_KEYS.clear()

    @pytest.mark.parametrize(
        "base_url",
        [
            "http://192.168.1.20:8080/v1",
            "http://10.0.0.5:11434/v1",
            "http://172.16.4.2:8000/v1",
            "http://100.80.1.2:8080/v1",
            "http://127.0.0.1:8080/v1",
            "http://localhost:8080/v1",
            "http://halogen.localhost:8080/v1",
            "http://[::1]:8080/v1",
            "http://[fd12:3456:789a::1]:8080/v1",
            "http://[::ffff:192.168.1.20]:8080/v1",
            "http://halogen.local:8080/v1",
        ],
    )
    def test_auth_free_local_custom_provider_logs_debug_once_and_never_warns(
        self, tmp_path, monkeypatch, caplog, base_url
    ):
        home = tmp_path / ".hermes"
        _write_named_custom_home(
            home, name="FAEX1 Halogen", slug="faex1-halogen", base_url=base_url
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        captured: list[dict] = []

        def _capture_create(**kwargs):
            captured.append(dict(kwargs))
            return MagicMock(api_key=kwargs.get("api_key"), base_url=kwargs.get("base_url"))

        with (
            patch.object(ac, "_create_openai_client", side_effect=_capture_create),
            caplog.at_level(logging.DEBUG, logger="agent.auxiliary_client"),
        ):
            for _ in range(3):
                client, model = resolve_provider_client("custom:faex1-halogen", "local-model")
                assert client is not None
                assert model == "local-model"

        assert [call["api_key"] for call in captured] == ["no-key-required"] * 3
        placeholder_recs = [
            r for r in caplog.records if "no resolvable api_key" in r.getMessage()
        ]
        assert len(placeholder_recs) == 1
        assert placeholder_recs[0].levelno == logging.DEBUG
        assert not any(r.levelno >= logging.WARNING for r in placeholder_recs)

    def test_routable_custom_provider_warns_once_per_profile(self, tmp_path, monkeypatch, caplog):
        home_a = tmp_path / "profile-a"
        home_b = tmp_path / "profile-b"
        url = "https://inference.example.com/v1"
        _write_named_custom_home(home_a, name="Remote Gateway", slug="remote-gw", base_url=url)
        _write_named_custom_home(home_b, name="Remote Gateway", slug="remote-gw", base_url=url)

        def _fake_create(**kwargs):
            return MagicMock(api_key=kwargs.get("api_key"), base_url=kwargs.get("base_url"))

        with (
            patch.object(ac, "_create_openai_client", side_effect=_fake_create),
            caplog.at_level(logging.DEBUG, logger="agent.auxiliary_client"),
        ):
            monkeypatch.setenv("HERMES_HOME", str(home_a))
            for _ in range(3):
                resolve_provider_client("custom:remote-gw", "remote-model")

            recs_a = [r for r in caplog.records if "no resolvable api_key" in r.getMessage()]
            assert len(recs_a) == 1
            assert recs_a[0].levelno == logging.WARNING

            monkeypatch.setenv("HERMES_HOME", str(home_b))
            resolve_provider_client("custom:remote-gw", "remote-model")
            resolve_provider_client("custom:remote-gw", "remote-model")

        recs_all = [r for r in caplog.records if "no resolvable api_key" in r.getMessage()]
        assert len(recs_all) == 2
        assert all(r.levelno == logging.WARNING for r in recs_all)

    def test_local_custom_provider_with_unset_declared_key_env_still_warns(
        self, tmp_path, monkeypatch, caplog
    ):
        home = tmp_path / ".hermes"
        _write_named_custom_home(
            home,
            name="Authed LAN Proxy",
            slug="authed-lan",
            base_url="http://192.168.1.20:8080/v1",
            extra={"key_env": "HALOGEN_MISSING_TOKEN"},
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.delenv("HALOGEN_MISSING_TOKEN", raising=False)

        with (
            patch.object(
                ac,
                "_create_openai_client",
                side_effect=lambda **kw: MagicMock(api_key=kw.get("api_key"), base_url=kw.get("base_url")),
            ),
            caplog.at_level(logging.DEBUG, logger="agent.auxiliary_client"),
        ):
            resolve_provider_client("custom:authed-lan", "local-model")
            resolve_provider_client("custom:authed-lan", "local-model")

        recs = [r for r in caplog.records if "no resolvable api_key" in r.getMessage()]
        assert len(recs) == 1
        assert recs[0].levelno == logging.WARNING

    def test_link_local_metadata_address_is_not_treated_as_auth_free_local(
        self, tmp_path, monkeypatch, caplog
    ):
        home = tmp_path / ".hermes"
        _write_named_custom_home(
            home,
            name="Metadata Host",
            slug="meta-host",
            base_url="http://169.254.169.254/v1",
        )
        monkeypatch.setenv("HERMES_HOME", str(home))

        with (
            patch.object(
                ac,
                "_create_openai_client",
                side_effect=lambda **kw: MagicMock(api_key=kw.get("api_key"), base_url=kw.get("base_url")),
            ),
            caplog.at_level(logging.DEBUG, logger="agent.auxiliary_client"),
        ):
            resolve_provider_client("custom:meta-host", "local-model")

        recs = [r for r in caplog.records if "no resolvable api_key" in r.getMessage()]
        assert len(recs) == 1
        assert recs[0].levelno == logging.WARNING
