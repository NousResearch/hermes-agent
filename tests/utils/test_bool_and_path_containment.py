"""Contract and update-skew tests for utils.booleans and utils.path_containment."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

from utils.booleans import FALSY_STRINGS, parse_bool, parse_bool_token
from utils.env import TRUTHY_STRINGS
from utils.path_containment import is_within


def test_parse_bool_token_and_default_preservation():
    for tok in TRUTHY_STRINGS:
        assert parse_bool_token(f"  {tok.upper()}  ") is True
    for tok in FALSY_STRINGS:
        assert parse_bool_token(f" {tok.upper()} ") is False
    assert parse_bool_token("no") is False
    assert parse_bool_token("") is None
    assert parse_bool_token("maybe") is None

    assert parse_bool(None, default=True) is True
    assert parse_bool("maybe", default=True) is True
    assert parse_bool("off", default=True) is False
    assert parse_bool(False, default=True) is False
    assert parse_bool(True, default=False) is True
    assert parse_bool(float("nan"), default=True) is True
    assert parse_bool(float("nan"), default=False) is False
    assert parse_bool(0, default=True) is False
    assert parse_bool(2, default=False) is True
    assert parse_bool(["not-a-bool"], default=False) is False
    assert parse_bool({"not": "a-bool"}, default=True) is True


def test_migrated_bool_token_callers_and_moa_compat_alias(tmp_path, monkeypatch):
    from gateway.run_config_loaders import _allow_silence_value
    from hermes_cli import moa_config
    from hermes_cli.gateway_multiplex_mode import explicit_multiplex_flag
    from hermes_cli.profiles import _standalone_truthy

    assert _allow_silence_value("false") is False
    assert _allow_silence_value("true") is None
    assert _allow_silence_value(True) is True

    assert _standalone_truthy("yes") is True
    assert _standalone_truthy("off") is False
    assert _standalone_truthy("invalid") is False

    # Catalog plugin compatibility (hermes-council imports hermes_cli.moa_config._coerce_bool).
    assert moa_config._coerce_bool(None) is True
    assert moa_config._coerce_bool("off", True) is False
    assert moa_config._coerce_bool("maybe", True) is True

    monkeypatch.delenv("GATEWAY_MULTIPLEX_PROFILES", raising=False)
    (tmp_path / "config.yaml").write_text("gateway:\n  multiplex_profiles: 'false'\n", encoding="utf-8")
    assert explicit_multiplex_flag(tmp_path) is False


def test_mixed_version_update_imports_succeed_with_preupdate_cached_utils(monkeypatch):
    """A worker that cached pre-update utils.env / utils.path_safety before `hermes update`
    must still import utils.booleans, utils.path_containment, utils.path_component, and
    gateway.bot_loop_guard cleanly."""
    preupdate_env = types.ModuleType("utils.env")
    preupdate_env.__dict__["TRUTHY_STRINGS"] = frozenset({"1", "true", "yes", "on"})
    preupdate_path_safety = types.ModuleType("utils.path_safety")

    monkeypatch.setitem(sys.modules, "utils.env", preupdate_env)
    monkeypatch.setitem(sys.modules, "utils.path_safety", preupdate_path_safety)
    for mod in ("utils.booleans", "utils.path_containment", "utils.path_component", "gateway.bot_loop_guard"):
        monkeypatch.delitem(sys.modules, mod, raising=False)

    booleans = importlib.import_module("utils.booleans")
    containment = importlib.import_module("utils.path_containment")
    component = importlib.import_module("utils.path_component")
    bot_guard = importlib.import_module("gateway.bot_loop_guard")

    assert booleans.parse_bool("off", default=True) is False
    assert containment.is_within("../child", "..") is True
    assert component.safe_path_component("job1") == "job1"
    assert bot_guard.settings_from_config({"gateway": {"bot_loop_guard": {"enabled": "off"}}}).enabled is False


def test_warm_preupdate_reader_importing_bool_token_from_cold_gateway_config(monkeypatch):
    """Reverse mixed-version skew: a v1.0.3 process with warm hermes_cli.profiles and cold
    gateway.config imports _bool_token from the new gateway.config on demand."""
    monkeypatch.delitem(sys.modules, "gateway.config", raising=False)
    from gateway.config import _bool_token

    assert _bool_token("yes") is True
    assert _bool_token("off") is False
    assert _bool_token("maybe") is None


def test_is_within_lexical_and_relative_parent_escape(tmp_path):
    root = tmp_path / "workspace"
    child = root / "sub" / "file.txt"
    sibling = tmp_path / "workspace2" / "file.txt"
    child.parent.mkdir(parents=True)
    sibling.parent.mkdir(parents=True)
    child.write_text("ok")
    sibling.write_text("nope")

    assert is_within(root, root) is True
    assert is_within(child, root) is True
    assert is_within(sibling, root) is False
    assert is_within(root / ".." / "workspace2" / "file.txt", root) is False
    assert is_within("../outside", ".") is False
    assert is_within("../../outside", "..") is False
    assert is_within("../child", "..") is True
    assert is_within("", root) is False
    assert is_within(root, "") is False


@pytest.mark.platforms("posix")
def test_is_within_posix_root_and_symlink_escape(tmp_path):
    assert is_within(Path("/etc/passwd"), Path("/")) is True
    assert is_within("/etc/passwd", "/") is True

    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    link = root / "escape.txt"
    link.symlink_to(outside)
    assert is_within(link, root, resolve=False) is True
    assert is_within(link, root, resolve=True) is False
