"""The cut-site scrubber loads in a process whose exact-value registries predate it.

``hermes update`` swaps the files under a running process. A kanban worker that booted on the
previous release, mid-turn across the update, first imports the tool executor (and through it
``tools.results`` and this scrubber) from the pulled tree on its next tool call, while its
``agent.redact_secret_sources`` / ``agent.redact_vault_values`` are still the ones it booted with.
"""

from __future__ import annotations

import importlib
import sys
import types

import agent
import agent.redaction

_EXACT_STREAM = "agent.redaction.exact_stream"


def _module(name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    vars(module).update(attrs)
    return module


def _previous_release_registries(monkeypatch) -> None:
    """Registry modules with only what v0.23.5 had: whole-text scrubbers, no value readers."""
    current = importlib.import_module(_EXACT_STREAM)  # restored on teardown, module and attribute
    monkeypatch.setattr(agent.redaction, "exact_stream", current)
    monkeypatch.delitem(sys.modules, _EXACT_STREAM)
    previous = {
        "redact_secret_sources": _module(
            "agent.redact_secret_sources", REDACTED_SECRET_SOURCE_VALUE="«redacted:secret-source»",
            publish_secret_source_values=lambda hermes_home, values: None,
            redact_secret_source_values=lambda text: text),
        "redact_vault_values": _module(
            "agent.redact_vault_values", register_vault_redaction_value=lambda value: None,
            redact_registered_vault_values=lambda text: text),
    }
    for name, module in previous.items():
        monkeypatch.setitem(sys.modules, f"agent.{name}", module)
        monkeypatch.setattr(agent, name, module)


def test_a_worker_booted_on_the_previous_release_imports_the_pulled_scrubber(monkeypatch):
    _previous_release_registries(monkeypatch)

    exact_stream = importlib.import_module(_EXACT_STREAM)

    text = "conn=hunter2-Prod-DB! " * 4
    assert exact_stream.redact_exact_values(text) == text
    scrubber = exact_stream.ExactValueStreamScrubber()
    assert scrubber.feed(text[:9]) + scrubber.feed(text[9:]) + scrubber.flush() == text
