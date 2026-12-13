"""#111105: a config.yaml replacement that keeps mtime and size (``cp -p``, ``rsync -t``, a
timestamp-pinning writer) must still invalidate the load_config() cache, while an unchanged
file keeps serving the cached object."""
import os
import shutil
from unittest.mock import patch

from hermes_cli import config as config_mod


def _replace_pinning_mtime(path, content: str) -> None:
    before = path.stat()
    other = path.with_name("other.yaml")
    other.write_text(content, encoding="utf-8")
    # ctime ticks at the kernel's coarse clock (~4 ms): an in-place rewrite inside the tick of the
    # cached read leaves every stat field equal. Wait until the fs clock has passed that ctime.
    while other.stat().st_ctime_ns <= before.st_ctime_ns:
        os.utime(other)
    shutil.copy2(other, path)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_load_config_sees_replacement_with_pinned_mtime_and_size(tmp_path):
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        config_mod._LOAD_CONFIG_CACHE.clear()
        config_mod._RAW_CONFIG_CACHE.clear()
        cfg = tmp_path / "config.yaml"
        cfg.write_text("model:\n  default: aaaa-route\n", encoding="utf-8")
        first = config_mod._load_config_impl(want_deepcopy=False)
        assert config_mod._load_config_impl(want_deepcopy=False) is first  # unchanged file: cache hit
        _replace_pinning_mtime(cfg, "model:\n  default: bbbb-route\n")
        assert config_mod.load_config()["model"]["default"] == "bbbb-route"


def test_compatible_custom_providers_cache_returns_isolated_copies_and_invalidates(tmp_path, monkeypatch):
    import hermes_cli.config as config_mod
    from hermes_cli.config_providers import get_compatible_custom_providers, get_custom_provider_context_length

    home = tmp_path / "hermes-home"
    home.mkdir()
    cfg_path = home / "config.yaml"
    cfg_path.write_text(
        "custom_providers:\n"
        "  - name: local-a\n"
        "    base_url: http://127.0.0.1:19100/v1\n"
        "    extra_body:\n"
        "      reasoning: {effort: low}\n"
        "      stop: [END]\n"
        "    models:\n"
        "      - id: m1\n"
        "        context_length: 131072\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    config_mod._LOAD_CONFIG_CACHE.clear()

    first = get_compatible_custom_providers()
    assert first[0]["name"] == "local-a"
    assert get_custom_provider_context_length("m1", "http://127.0.0.1:19100/v1") == 131072
    # Mutating the returned list/entry must not poison subsequent cached reads.
    first[0]["name"] = "mutated"
    first[0]["models"]["injected"] = {"context_length": 999999}
    first[0]["extra_body"]["reasoning"]["effort"] = "high"
    first[0]["extra_body"]["stop"].append("later")
    second = get_compatible_custom_providers()
    assert second[0]["name"] == "local-a"
    assert list(second[0]["models"]) == ["m1"]
    expected = {"reasoning": {"effort": "low"}, "stop": ["END"]}
    assert second[0]["extra_body"] == expected
    assert config_mod.load_config()["custom_providers"][0]["extra_body"] == expected

    # Updating config.yaml must invalidate the route index.
    cfg_path.write_text(
        "custom_providers:\n"
        "  - name: local-b\n"
        "    base_url: http://127.0.0.1:19100/v1\n"
        "    models:\n"
        "      - id: m1\n"
        "        context_length: 262144\n",
        encoding="utf-8",
    )
    assert get_custom_provider_context_length("m1", "http://127.0.0.1:19100/v1") == 262144
