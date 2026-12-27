import textwrap

import pytest
import hermes_yaml as yaml

from hermes_cli.config import load_config, save_config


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






