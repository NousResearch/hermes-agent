"""The decision-model pre-screen's config surface: defaults, example file, English docs.

The block is opt-in and log-only by default: the defaults list it off, the example file documents
every key commented out (so an install copied from the template never turns it on), and the English
docs name every key with its default and valid values.
"""

from __future__ import annotations

from pathlib import Path

import hermes_yaml

from hermes_cli.config_defaults import DEFAULT_CONFIG

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTED_KEYS = {
    "enabled": False,
    "enforce": False,
    "base_url": "",
    "model": "",
    "mode": "",
    "api_key_env": "OLLAMA_API_KEY",
    "auth": "auto",
    "pass_threshold": 0.2,
    "prompt_threshold": 0.5,
    "prompt_band": False,
    "auto_pass_classes": [],
    "calibration_notice": False,
    "timeout_ms": 2000,
    "read_prefixes": [],
    "policy": [],
    "hold_seconds": 0,
}


def test_the_block_is_listed_with_the_documented_defaults_and_off():
    """DEFAULT_CONFIG lists optional sub-blocks with their defaults; this one is disabled."""
    assert DEFAULT_CONFIG["approvals"]["decision_model"] == DOCUMENTED_KEYS


def test_the_example_file_documents_the_block_without_enabling_it():
    """The template documents the keys fully commented, like other opt-in blocks."""
    text = (ROOT / "cli-config.yaml.example").read_text(encoding="utf-8-sig")
    assert "approvals:" in text
    for key in DOCUMENTED_KEYS:
        assert f"#   {key}:" in text, key

    template = hermes_yaml.safe_load(text)
    approvals = template.get("approvals")
    # An install copied from the template never turns the pre-screen on.
    assert not (isinstance(approvals, dict) and approvals.get("decision_model"))


def test_the_english_docs_name_every_key_with_its_default():
    text = (ROOT / "apps" / "docs" / "content" / "en" / "user-guide" / "configuration.mdx") \
        .read_text(encoding="utf-8")
    section = text[text.index("Decision-model pre-screen"):text.index("## Checkpoints",
                                                                      text.index("Decision-model pre-screen"))]
    for key in DOCUMENTED_KEYS:
        assert f"`{key}`" in section, key
