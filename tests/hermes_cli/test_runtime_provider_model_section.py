"""``_get_model_config``: a frozen route serves an independent copy of its own ``model`` section,
without copying unrelated settings."""

from __future__ import annotations

import hermes_yaml as yaml

from hermes_cli import runtime_provider as rp


def _write_home(tmp_path, monkeypatch, model):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump({"model": model}), encoding="utf-8")
    return home


def test_frozen_route_model_section_is_its_own_and_independent(tmp_path, monkeypatch):
    home = _write_home(tmp_path, monkeypatch, {"default": "live-m", "provider": "custom",
                                                "base_url": "http://127.0.0.1:9/v1"})
    snapshot = {"model": {"default": {"model": "frozen-m", "provider": "custom"},
                          "base_url": "http://127.0.0.1:8/v1", "extra_body": {"tags": ["a"]}}}
    with rp.frozen_runtime_config(snapshot):
        first = rp._get_model_config()
        first["extra_body"]["tags"].append("leak")
        first["extra_body"]["new"] = 1
        (home / "config.yaml").write_text(yaml.safe_dump({"model": {"default": "edited"}}), encoding="utf-8")
        second = rp._get_model_config()
    assert second == {"default": "frozen-m", "provider": "custom", "base_url": "http://127.0.0.1:8/v1",
                      "extra_body": {"tags": ["a"]}}
    assert snapshot["model"]["extra_body"] == {"tags": ["a"]}
    assert rp._get_model_config()["default"] == "edited"


def test_frozen_model_reads_do_not_copy_unrelated_settings():
    copies = []

    class CountCopies:
        def __deepcopy__(self, memo):
            copies.append(1)
            return self

    with rp.frozen_runtime_config({"model": {"default": "frozen-m"}, "other": CountCopies()}):
        copies.clear()  # Building the snapshot itself may copy all its settings.
        assert rp._get_model_config()["default"] == "frozen-m"
        assert rp._get_model_config()["default"] == "frozen-m"
        assert not copies
