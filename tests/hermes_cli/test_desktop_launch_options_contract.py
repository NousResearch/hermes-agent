"""External launcher contract for ``_desktop_launch_options()`` (#125852).

Launchers outside this repo — Omarchy's packaged ``/usr/bin/hermes-desktop``
among them — unpack the options as a four-tuple. The renderer-accessibility
value appended by #118271 made every exactly-four wrapper die with
``ValueError: too many values to unpack`` before Electron started. These tests
pin the four-value contract and keep the accessibility opt-out reachable
through its own accessor, so the launch environment still bridges it.
"""

import argparse

from hermes_cli import main_desktop


def _patch_config(monkeypatch, desktop_cfg):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"desktop": desktop_cfg})


def test_launch_options_keep_the_four_value_unpack_contract(monkeypatch):
    """The packaged-wrapper shape still works: ``flags, gpu, store, ozone = ...``."""
    _patch_config(monkeypatch, {
        "electron_flags": "--force-color-profile=srgb",
        "disable_gpu": True,
        "password_store": "kwallet6",
        "ozone_platform_hint": "wayland",
    })
    flags, gpu, store, ozone = main_desktop._desktop_launch_options()
    assert flags == ["--force-color-profile=srgb"]
    assert gpu == "1"
    assert store == "kwallet6"
    assert ozone == "wayland"


def test_renderer_accessibility_is_a_separate_accessor(monkeypatch):
    """The opt-out stays reachable without a fifth positional value."""
    _patch_config(monkeypatch, {"renderer_accessibility": "off"})
    assert main_desktop._desktop_renderer_accessibility() is False
    _patch_config(monkeypatch, {})
    assert main_desktop._desktop_renderer_accessibility() is True


def test_launch_env_still_bridges_the_accessibility_opt_out(monkeypatch, tmp_path):
    for var in ("HERMES_DESKTOP_DISABLE_GPU", "ELECTRON_OZONE_PLATFORM_HINT",
                "HERMES_DESKTOP_PASSWORD_STORE", "HERMES_DESKTOP_RENDERER_ACCESSIBILITY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(main_desktop, "_detect_linux_password_store", lambda: None)
    _patch_config(monkeypatch, {"renderer_accessibility": False})
    env, _flags = main_desktop._desktop_launch_env(argparse.Namespace(cwd=str(tmp_path)))
    assert env["HERMES_DESKTOP_RENDERER_ACCESSIBILITY"] == "0"


def test_malformed_config_keeps_launch_defaults(monkeypatch):
    def boom():
        raise ValueError("malformed config")

    monkeypatch.setattr("hermes_cli.config.load_config", boom)
    flags, gpu, store, ozone = main_desktop._desktop_launch_options()
    assert (flags, gpu, store, ozone) == ([], "auto", "auto", "auto")
    assert main_desktop._desktop_renderer_accessibility() is True