"""Config knobs for gateway concurrency cadence: housekeeping tick/pool width and the
change-watcher interval scale. Defaults must mirror the historical hardcoded constants."""
import os
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig
from hermes_cli.config_defaults import DEFAULT_CONFIG


@pytest.fixture
def isolated_home(tmp_path):
    """Point HERMES_HOME at a temp dir with a minimal .env so load_gateway_config() reads a
    canonical config.yaml instead of the operator's real home."""
    (tmp_path / ".env").write_text("")
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        yield tmp_path


def test_defaults_match_historical_constants():
    cfg = GatewayConfig.from_dict({})
    assert cfg.housekeeping_interval_seconds == 60
    assert cfg.housekeeping_max_workers == 4
    assert cfg.change_watch_interval_scale == 1.0


def test_nested_gateway_section_parsed():
    cfg = GatewayConfig.from_dict({"gateway": {
        "housekeeping_interval_seconds": 300,
        "housekeeping_max_workers": 8,
        "change_watch_interval_scale": 2.5,
    }})
    assert cfg.housekeeping_interval_seconds == 300
    assert cfg.housekeeping_max_workers == 8
    assert cfg.change_watch_interval_scale == 2.5


def test_defaults_file_documents_the_knobs():
    gw = DEFAULT_CONFIG.get("gateway") or {}
    assert gw.get("housekeeping_interval_seconds") == 60
    assert gw.get("housekeeping_max_workers") == 4
    assert gw.get("change_watch_interval_scale") == 1.0


def test_out_of_range_scale_falls_back():
    cfg = GatewayConfig.from_dict({"gateway": {"change_watch_interval_scale": 0.0}})
    assert cfg.change_watch_interval_scale == 1.0


# --- Real boot path: canonical config.yaml must reach the knobs through the loader bridge.
# These cover the blocking review finding: from_dict() parses the keys, but real YAML startup
# only honours keys present in _TOPLEVEL_BRIDGE. Without the bridge, load_gateway_config()
# silently returned defaults no matter what config.yaml said.

_NESTED_YAML = """\
gateway:
  housekeeping_interval_seconds: 300
  housekeeping_max_workers: 16
  change_watch_interval_scale: 2.5
"""

_TOPLEVEL_YAML = """\
housekeeping_interval_seconds: 300
housekeeping_max_workers: 16
change_watch_interval_scale: 2.5
"""


def test_nested_yaml_knobs_bridge_through_load_gateway_config(isolated_home):
    from gateway.config import load_gateway_config
    (isolated_home / "config.yaml").write_text(_NESTED_YAML)
    cfg = load_gateway_config()
    assert cfg.housekeeping_interval_seconds == 300
    assert cfg.housekeeping_max_workers == 16
    assert cfg.change_watch_interval_scale == 2.5


def test_toplevel_yaml_knobs_bridge_through_load_gateway_config(isolated_home):
    from gateway.config import load_gateway_config
    (isolated_home / "config.yaml").write_text(_TOPLEVEL_YAML)
    cfg = load_gateway_config()
    assert cfg.housekeeping_interval_seconds == 300
    assert cfg.housekeeping_max_workers == 16
    assert cfg.change_watch_interval_scale == 2.5


def test_absent_yaml_knobs_keep_historical_defaults(isolated_home):
    from gateway.config import load_gateway_config
    (isolated_home / "config.yaml").write_text("gateway:\n  multiplex_profiles: true\n")
    cfg = load_gateway_config()
    assert cfg.housekeeping_interval_seconds == 60
    assert cfg.housekeeping_max_workers == 4
    assert cfg.change_watch_interval_scale == 1.0


def test_watch_interval_scale_reads_toplevel_spelling(isolated_home):
    # The TUI watcher must honour the top-level spelling, not only the nested gateway: section.
    from tui_gateway.change_watcher import _watch_interval_scale
    (isolated_home / "config.yaml").write_text(_TOPLEVEL_YAML)
    assert _watch_interval_scale() == 2.5


def test_watch_interval_scale_reads_nested_spelling(isolated_home):
    from tui_gateway.change_watcher import _watch_interval_scale
    (isolated_home / "config.yaml").write_text(_NESTED_YAML)
    assert _watch_interval_scale() == 2.5


def test_housekeeping_factory_uses_runner_config_width(monkeypatch):
    # The registry factory reads the LIVE runner's config width (authoritative), not a global
    # re-load — pins the wiring so a future refactor cannot silently drop the knob.
    import gateway.run as run_mod
    from gateway.turn_setup_io import _housekeeping_executor_factory

    class _FakeConfig:
        housekeeping_max_workers = 16

    class _FakeRunner:
        config = _FakeConfig()

    monkeypatch.setattr(run_mod, "_gateway_runner_ref", lambda: _FakeRunner())
    pool = _housekeeping_executor_factory()
    assert pool._max_workers == 16
    pool.shutdown(wait=False)


def test_housekeeping_factory_falls_back_without_runner(monkeypatch):
    # No runner registered (early import / bare test) -> historical width 4, never raises.
    import gateway.run as run_mod
    from gateway.turn_setup_io import _housekeeping_executor_factory

    monkeypatch.setattr(run_mod, "_gateway_runner_ref", lambda: None)
    pool = _housekeeping_executor_factory()
    assert pool._max_workers == 4
    pool.shutdown(wait=False)


def test_housekeeping_factory_warns_when_runner_config_unreadable(monkeypatch, caplog):
    # A LIVE runner whose config cannot yield a width must not silently pin width 4:
    # the fallback has to be observable (a warning), not swallowed (MoA round-2 convergence).
    import logging
    import gateway.run as run_mod
    from gateway.turn_setup_io import _housekeeping_executor_factory

    class _JunkConfig:
        housekeeping_max_workers = "lots"  # non-coercible -> int() raises inside the factory

    class _RunnerWithJunkConfig:
        config = _JunkConfig()

    monkeypatch.setattr(run_mod, "_gateway_runner_ref", lambda: _RunnerWithJunkConfig())
    with caplog.at_level(logging.WARNING, logger="gateway.turn_setup_io"):
        pool = _housekeeping_executor_factory()
    assert pool._max_workers == 4  # degrades to the historical width, does not crash
    assert any("housekeeping_max_workers" in rec.getMessage() for rec in caplog.records), \
        "fallback with a live runner present must be logged, not silent"
    pool.shutdown(wait=False)


def test_housekeeping_factory_warns_when_runner_config_missing(monkeypatch, caplog):
    # A live runner with config=None (round-3 nano BLOCKER) must warn, not silently default.
    import logging
    import gateway.run as run_mod
    from gateway.turn_setup_io import _housekeeping_executor_factory

    class _RunnerNoConfig:
        config = None

    monkeypatch.setattr(run_mod, "_gateway_runner_ref", lambda: _RunnerNoConfig())
    with caplog.at_level(logging.WARNING, logger="gateway.turn_setup_io"):
        pool = _housekeeping_executor_factory()
    assert pool._max_workers == 4
    assert any("no config object" in rec.getMessage() for rec in caplog.records), \
        "runner present with no config must be observable, not a silent default"
    pool.shutdown(wait=False)


def test_housekeeping_factory_warns_on_unexpected_ref_failure(monkeypatch, caplog):
    # A non-ImportError failure resolving the runner ref (round-3 nano BLOCKER) is
    # unexpected post-init and must be observable, not folded into the quiet no-runner path.
    import logging
    import gateway.run as run_mod
    from gateway.turn_setup_io import _housekeeping_executor_factory

    def _boom():
        raise RuntimeError("weakref resolution exploded")

    monkeypatch.setattr(run_mod, "_gateway_runner_ref", _boom)
    with caplog.at_level(logging.WARNING, logger="gateway.turn_setup_io"):
        pool = _housekeeping_executor_factory()
    assert pool._max_workers == 4
    assert any("could not resolve the gateway runner" in rec.getMessage() for rec in caplog.records), \
        "unexpected ref-resolution failure must warn, not silently default"
    pool.shutdown(wait=False)


def test_housekeeping_factory_silent_on_no_runner(monkeypatch, caplog):
    # The intentional no-runner case (early import / bare test) stays QUIET — no warning.
    import logging
    import gateway.run as run_mod
    from gateway.turn_setup_io import _housekeeping_executor_factory

    monkeypatch.setattr(run_mod, "_gateway_runner_ref", lambda: None)
    with caplog.at_level(logging.WARNING, logger="gateway.turn_setup_io"):
        pool = _housekeeping_executor_factory()
    assert pool._max_workers == 4
    assert not [rec for rec in caplog.records if "housekeeping" in rec.getMessage().lower()], \
        "no-runner fallback is the documented quiet case and must not warn"
    pool.shutdown(wait=False)


@pytest.mark.parametrize("bad_width", [0, -1, None, False, "", "lots", 3.5])
def test_housekeeping_factory_warns_on_invalid_width(monkeypatch, caplog, bad_width):
    # A present-but-invalid width (falsy, wrong type, or <1) is invalid config, not an
    # intentional default: it must warn and fall back, never silently become 4 (round-4 nano).
    import logging
    import gateway.run as run_mod
    from gateway.turn_setup_io import _housekeeping_executor_factory

    class _Cfg:
        housekeeping_max_workers = bad_width

    class _Runner:
        config = _Cfg()

    monkeypatch.setattr(run_mod, "_gateway_runner_ref", lambda: _Runner())
    with caplog.at_level(logging.WARNING, logger="gateway.turn_setup_io"):
        pool = _housekeeping_executor_factory()
    assert pool._max_workers == 4
    assert any("housekeeping_max_workers" in rec.getMessage() for rec in caplog.records), \
        f"invalid width {bad_width!r} must warn, not silently default"
    pool.shutdown(wait=False)


def test_housekeeping_factory_silent_when_knob_unset(monkeypatch, caplog):
    # Config present but knob intentionally absent -> documented quiet default (not a failure).
    import logging
    import gateway.run as run_mod
    from gateway.turn_setup_io import _housekeeping_executor_factory

    class _CfgNoKnob:
        pass  # no housekeeping_max_workers attribute

    class _Runner:
        config = _CfgNoKnob()

    monkeypatch.setattr(run_mod, "_gateway_runner_ref", lambda: _Runner())
    with caplog.at_level(logging.WARNING, logger="gateway.turn_setup_io"):
        pool = _housekeeping_executor_factory()
    assert pool._max_workers == 4
    assert not [rec for rec in caplog.records if "housekeeping" in rec.getMessage().lower()], \
        "knob-unset default is intentional and must stay quiet"
    pool.shutdown(wait=False)
