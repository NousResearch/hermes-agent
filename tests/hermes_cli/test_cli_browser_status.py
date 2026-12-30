"""`/browser status` reports the effective local engine when Lightpanda is shadowed."""

from hermes_cli.cli_commands_mixin import _browser_status, _t


def _local_lightpanda_status(monkeypatch, *, use_real_profile):
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setattr("browser.session_cloud.get_cloud_provider", lambda: None)
    monkeypatch.setattr("browser.session_cloud.get_browser_engine", lambda: "lightpanda")
    monkeypatch.setattr("browser.lightpanda.using_lightpanda_engine", lambda: True)
    monkeypatch.setattr("browser.session_cdp.get_cdp_override_raw", lambda: "")
    monkeypatch.setattr("browser.session_cloud.use_real_profile", lambda: use_real_profile)
    monkeypatch.setattr("tools.browser_use_cli._read_browser_cfg", dict)
    monkeypatch.setattr(
        "tools.browser_use_cli.is_legacy_browser_use_cloud_config", lambda _cfg: False
    )
    monkeypatch.setattr(
        "browser.lightpanda.find_lightpanda_binary", lambda: "/usr/bin/lightpanda"
    )


def test_shadowed_lightpanda_shows_effective_local_mode_and_reason(monkeypatch, capsys):
    _local_lightpanda_status(monkeypatch, use_real_profile=True)

    _browser_status()

    out = capsys.readouterr().out
    headline = _t("browser.status_auto")
    reason = "browser.use_real_profile is on (Lightpanda cannot load a Chromium profile)"
    warning = _t("browser.engine_not_in_use", reason=reason)
    assert headline in out
    assert _t("browser.status_lightpanda") not in out
    assert _t("browser.status_lightpanda_note") not in out
    assert warning in out
    assert out.index(headline) < out.index(warning)


def test_unshadowed_lightpanda_keeps_headline_and_note(monkeypatch, capsys):
    _local_lightpanda_status(monkeypatch, use_real_profile=False)

    _browser_status()

    out = capsys.readouterr().out
    assert _t("browser.status_lightpanda") in out
    assert _t("browser.status_lightpanda_note") in out
    assert _t("browser.status_auto") not in out
    assert _t("browser.binary", path="/usr/bin/lightpanda") in out
