"""``hermes doctor`` names the Relay plugin files the runtime actually loads.

Relay discovers user and system ``plugins.toml`` files outside the Hermes home, so doctor is the one
Hermes surface that shows a user which files apply. It must agree with what initialization loads.
"""

import hashlib
from types import SimpleNamespace

import pytest

from agent import relay_runtime
from hermes_cli.doctor_config import _check_relay_plugins

ENABLED_OBSERVABILITY = (
    "version = 1\n\n[[components]]\nkind = \"observability\"\nenabled = true\n\n[components.config]\nversion = 4\n"
)


@pytest.mark.parametrize("explicit", [False, True], ids=["discovered", "explicit"])
def test_doctor_lists_the_files_the_runtime_loads(tmp_path, monkeypatch, capsys, explicit):
    relay = pytest.importorskip("nemo_relay")
    if getattr(relay, "_native", None) is None:
        pytest.skip("NeMo Relay native binding is unavailable on this platform")
    user_config = tmp_path / "xdg" / "nemo-relay" / "plugins.toml"
    user_config.parent.mkdir(parents=True)
    user_config.write_text(ENABLED_OBSERVABILITY, encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("ProgramData", str(tmp_path / "programdata"))
    if explicit:
        selected = tmp_path / "selected.toml"
        selected.write_text(ENABLED_OBSERVABILITY, encoding="utf-8")
        monkeypatch.setenv(relay_runtime.RELAY_PLUGINS_CONFIG_ENV, str(selected))
    else:
        monkeypatch.delenv(relay_runtime.RELAY_PLUGINS_CONFIG_ENV, raising=False)

    _check_relay_plugins(False)
    doctor_output = capsys.readouterr().out

    relay_runtime._reset_for_tests()
    host = relay_runtime.RelayRuntime(relay=relay, profile_key="profile")
    try:
        assert host._plugin_configuration_state is relay_runtime._RelayPluginConfigurationState.ACTIVE
        loaded = relay_runtime._activation_config_paths(relay_runtime._PLUGIN_CONFIGURATION._activation)
    finally:
        host.shutdown()
        relay_runtime._reset_for_tests()

    assert (str(user_config) in loaded) is not explicit
    assert "Relay plugins enabled" in doctor_output
    assert all(path in doctor_output for path in loaded)
    if explicit:
        assert str(user_config) not in doctor_output


def test_doctor_keeps_rules_from_lower_priority_files(tmp_path, monkeypatch):
    lower = tmp_path / "user.toml"
    lower.write_text(
        '[[plugins.policy.rules]]\nmatch_kind = "worker"\nstartup = "optional"\n', encoding="utf-8",
    )
    higher = tmp_path / "system.toml"
    higher.write_text(
        '[[plugins.policy.rules]]\nmatch_kind = "rust_dynamic"\nstartup = "required"\n', encoding="utf-8",
    )
    # Relay's report replaces arrays, but activation retains rules from both files.
    report = {
        "config": {"diagnostics": []},
        "config_paths": [str(lower), str(higher)],
        "resolved_config": {"components": [], "plugins": {"policy": {
            "rules": [{"match_kind": "rust_dynamic", "startup": "required"}],
        }}},
        "dynamic_plugins": [{
            "plugin_id": "example.worker", "kind": "worker", "selected": False,
            "failure": {"code": "compatibility_failed", "message": "Worker protocol is unsupported"},
        }],
    }
    monkeypatch.delenv(relay_runtime.RELAY_PLUGINS_CONFIG_ENV, raising=False)
    relay = SimpleNamespace(plugin=SimpleNamespace(validate=lambda *args, **kwargs: report))
    sources = relay_runtime.resolve_plugin_sources(relay=relay)
    assert not sources.errors
    assert sources.warnings == ("example.worker: Worker protocol is unsupported",)


@pytest.mark.parametrize(
    ("policy", "optional"),
    [
        ("", False),
        ('[plugins.policy.defaults]\nstartup = "optional"\n', True),
        ('[[plugins.policy.rules]]\nmatch_kind = "worker"\nstartup = "optional"\n', True),
        ('[[plugins.policy.rules]]\nmatch_kind = "rust_dynamic"\nstartup = "optional"\n', False),
        ('[[plugins.policy.rules]]\nmatch_plugin_id = "example.other"\nstartup = "optional"\n', False),
        (
            '[[plugins.policy.rules]]\nmatch_plugin_id = " example.legacy "\nstartup = "optional"\n',
            True,
        ),
        (
            '[plugins.policy.defaults]\nstartup = "optional"\n'
            '[plugins.policy.overrides."example.legacy"]\nstartup = "required"\n',
            False,
        ),
        (
            '[[plugins.policy.rules]]\nmatch_kind = "worker"\nstartup = "required"\n'
            '[plugins.policy.overrides." example.legacy "]\nstartup = "optional"\n',
            True,
        ),
    ],
    ids=["required", "optional", "kind", "other-kind", "other-id", "id", "required-override", "optional-override"],
)
def test_doctor_matches_dynamic_plugin_startup_policy(tmp_path, monkeypatch, capsys, policy, optional):
    relay = pytest.importorskip("nemo_relay")
    if getattr(relay, "_native", None) is None:
        pytest.skip("NeMo Relay native binding is unavailable on this platform")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("ProgramData", str(tmp_path / "programdata"))
    worker = tmp_path / "worker.bin"
    worker.write_bytes(b"This incompatible worker must never be executed.")
    digest = hashlib.sha256(worker.read_bytes()).hexdigest()
    manifest = tmp_path / "relay-plugin.toml"
    manifest.write_text(
        'manifest_version = 1\n[plugin]\nid = "example.legacy"\nname = "Legacy worker"\n'
        'version = "0.11.0"\nkind = "worker"\n[compat]\nrelay = ">=1.0,<2"\n'
        'worker_protocol = "grpc-v1"\n[capabilities]\nitems = ["plugin_worker"]\n'
        '[defaults]\nenabled = false\npriority = 100\n[source]\nartifact = "worker.bin"\n'
        f'[integrity]\nsha256 = "sha256:{digest}"\n'
        '[load]\nruntime = "command"\nentrypoint = "worker.bin"\n',
        encoding="utf-8",
    )
    config = tmp_path / "plugins.toml"
    config.write_text(
        f'{ENABLED_OBSERVABILITY}\n{policy}\n[[plugins.dynamic]]\nmanifest = "relay-plugin.toml"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv(relay_runtime.RELAY_PLUGINS_CONFIG_ENV, str(config))

    finding = _check_relay_plugins(False)
    output = capsys.readouterr().out
    assert "nvidia.nemo.relay.worker.v1" in output
    assert bool(finding.manual_issues) is not optional
    assert ("Relay will reject this plugin configuration" in output) is not optional
    if optional:
        assert "Relay plugins enabled" in output

    # Compare doctor's classification with the real host, without ever loading the obsolete worker.
    relay_runtime._reset_for_tests()
    host = relay_runtime.RelayRuntime(relay=relay, profile_key=str(tmp_path))
    try:
        expected = "ACTIVE" if optional else "FAILED"
        assert host._plugin_configuration_state.name == expected
    finally:
        host.shutdown()
        relay_runtime._reset_for_tests()
