import textwrap
import time

from hermes_cli.config import _env_ref_snapshot, _expand_env_vars, load_config, save_config

# A damaged value pasted into config.yaml: thousands of ``${`` and nothing to close them.
_REF_SCAN_SIZE = 30_000
_REF_SCAN_BUDGET_SECONDS = 2.0  # generous: the quadratic form needs >10s for this input
import pytest
import hermes_yaml as yaml


def _write_config(tmp_path, body: str):
    (tmp_path / "config.yaml").write_text(textwrap.dedent(body), encoding="utf-8")


def _read_config(tmp_path) -> str:
    return (tmp_path / "config.yaml").read_text(encoding="utf-8")




def test_save_config_preserves_unresolved_env_refs(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("MISSING_SECRET", raising=False)
    _write_config(
        tmp_path,
        """\
        custom_providers:
          - name: unresolved
            api_key: ${MISSING_SECRET}
            model: claude-opus-4-6
        model:
          default: claude-opus-4-6
        """,
    )

    config = load_config()
    config["display"]["compact"] = True
    save_config(config)

    assert "api_key: ${MISSING_SECRET}" in _read_config(tmp_path)


def test_save_config_allows_intentional_secret_value_change(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TU_ZI_API_KEY", "sk-old-secret")
    _write_config(
        tmp_path,
        """\
        custom_providers:
          - name: tuzi
            api_key: ${TU_ZI_API_KEY}
            model: claude-opus-4-6
        model:
          default: claude-opus-4-6
        """,
    )

    config = load_config()
    config["custom_providers"][0]["api_key"] = "sk-new-secret"
    save_config(config)

    saved = _read_config(tmp_path)
    assert "api_key: sk-new-secret" in saved
    assert "${TU_ZI_API_KEY}" not in saved


def test_save_config_keeps_typed_env_refs_until_the_user_changes_the_value(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name, value in {"CP_ON": "true", "CP_MAX": "7", "DENY": '["*curl*"]', "TURNS": "null"}.items():
        monkeypatch.setenv(name, value)
    _write_config(
        tmp_path,
        """\
        checkpoints:
          enabled: ${CP_ON}
          max_snapshots: ${CP_MAX}
        approvals:
          deny: ${DENY}
        agent:
          max_turns: ${TURNS}
        """,
    )
    refs = ("enabled: ${CP_ON}", "max_snapshots: ${CP_MAX}", "deny: ${DENY}", "max_turns: ${TURNS}")

    config = load_config()
    config["display"]["compact"] = True
    save_config(config)
    saved = _read_config(tmp_path)
    assert "compact: true" in saved and all(ref in saved for ref in refs)

    config = load_config()
    config["checkpoints"].update(enabled=False, max_snapshots=1)
    config["approvals"]["deny"].append("*wget*")
    config["agent"]["max_turns"] = 9
    save_config(config)
    assert not any(ref in _read_config(tmp_path) for ref in refs)
    config = load_config()
    assert config["checkpoints"]["enabled"] is False and config["checkpoints"]["max_snapshots"] == 1
    assert config["approvals"]["deny"] == ["*curl*", "*wget*"] and config["agent"]["max_turns"] == 9


def test_env_refs_keep_unmatchable_braces_verbatim(monkeypatch):
    monkeypatch.setenv("HAM_REF_A", "value-a")
    monkeypatch.delenv("HAM_REF_B", raising=False)
    unclosed = "${" * 300

    assert _expand_env_vars("${HAM_REF_A}" + unclosed) == "value-a" + unclosed
    assert _expand_env_vars(unclosed) == unclosed
    assert _expand_env_vars("${" * 2000 + "}") == "${" * 2000 + "}"
    assert _expand_env_vars("${HAM_REF_A:-${HAM_REF_B}}") == "${HAM_REF_A:-${HAM_REF_B}}"
    assert _expand_env_vars("${}") == "${}"
    assert _expand_env_vars("") == ""
    assert _env_ref_snapshot("${HAM_REF_A}" + unclosed) == {"HAM_REF_A": "value-a"}
    assert _env_ref_snapshot(unclosed) == {}
    assert _env_ref_snapshot("") == {}


def test_env_ref_expansion_is_linear_on_unclosed_brace_floods(monkeypatch):
    monkeypatch.setenv("HAM_REF_A", "value-a")
    unclosed = "${" * _REF_SCAN_SIZE

    started = time.perf_counter()
    assert _expand_env_vars("${HAM_REF_A}" + unclosed) == "value-a" + unclosed
    assert _expand_env_vars(unclosed) == unclosed
    assert _env_ref_snapshot("${HAM_REF_A}" + unclosed) == {"HAM_REF_A": "value-a"}
    assert _env_ref_snapshot(unclosed) == {}
    assert time.perf_counter() - started < _REF_SCAN_BUDGET_SECONDS


@pytest.mark.parametrize("edits", [
    pytest.param([(1, "b"), (0, "a")], id="reorder"),
    pytest.param([(1, "b")], id="remove-first"),
])
def test_save_config_keeps_env_refs_when_unnamed_rows_move(monkeypatch, tmp_path, edits):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ROW_KEY_A", "fake-row-key-a")
    monkeypatch.setenv("ROW_KEY_B", "fake-row-key-b")
    rows = [{"provider": "custom", "model": "a", "api_key": "${ROW_KEY_A}"},
            {"provider": "custom", "model": "b", "api_key": "${ROW_KEY_B}"}]
    _write_config(tmp_path, yaml.safe_dump({"fallback_providers": rows}))

    config = load_config()
    loaded = config["fallback_providers"]
    config["fallback_providers"] = [dict(loaded[i], model=model) for i, model in edits]
    save_config(config)

    saved = yaml.safe_load(_read_config(tmp_path))["fallback_providers"]
    assert saved == [dict(rows[i], model=model) for i, model in edits]


def test_save_config_keeps_a_literal_that_equals_another_rows_env_ref(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ROW_KEY_A", "fake-row-key-a")
    rows = [{"provider": "custom", "model": "a", "api_key": "${ROW_KEY_A}"},
            {"provider": "custom", "model": "b", "api_key": "fake-row-key-a"}]
    _write_config(tmp_path, yaml.safe_dump({"fallback_providers": rows}))

    config = load_config()
    config["fallback_providers"][1]["model"] = "c"
    save_config(config)

    assert yaml.safe_load(_read_config(tmp_path))["fallback_providers"] == [rows[0], dict(rows[1], model="c")]


@pytest.mark.parametrize("legacy", [False, True], ids=["fallback_providers", "legacy-fallback_model"])
def test_fallback_remove_keeps_the_remaining_entrys_env_ref(monkeypatch, tmp_path, legacy):
    """The kept entry changes place (or config key) and loses its trailing slash in one save."""
    from hermes_cli import fallback_cmd, setup

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ROW_KEY_A", "fake-row-key-a")
    monkeypatch.setenv("ROW_KEY_B", "fake-row-key-b")
    first, kept = ({"provider": "custom", "model": m, "base_url": f"http://{m}.example/v1/", "api_key": f"${{ROW_KEY_{m.upper()}}}"}
                   for m in "ab")
    _write_config(tmp_path, yaml.safe_dump(
        {"fallback_providers": [first], "fallback_model": kept} if legacy else {"fallback_providers": [first, kept]}))
    monkeypatch.setattr(setup, "_curses_prompt_choice", lambda *a, **k: 0)

    fallback_cmd.cmd_fallback_remove(None)

    saved = yaml.safe_load(_read_config(tmp_path))
    assert saved["fallback_providers"] == [dict(kept, base_url="http://b.example/v1")]
    assert "fallback_model" not in saved
