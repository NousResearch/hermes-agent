"""Kanban workflow definition: validation.

``DEFAULT_WORKFLOW`` is data the kernel does not consult yet (Phase 0 of #54818).
The manual move matrix is pinned to the live dashboard API in
``tests/plugins/test_kanban_workflow_matrix.py``.
"""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import pytest

from hermes_cli import kanban_workflow as kw


W = kw.DEFAULT_WORKFLOW


@pytest.mark.parametrize("mutate, message", [
    (lambda w: replace(w, columns=w.columns + (w.columns[0],)), "duplicate"),
    (lambda w: replace(w, columns=w.columns + (kw.Column(key=kw.ARCHIVED, label="A"),)), "reserved"),
    (lambda w: replace(w, manual=MappingProxyType({"ready": frozenset({"gone"})})), "manual"),
    (lambda w: replace(w, manual=MappingProxyType({"gone": frozenset({"ready"})})), "manual"),
])
def test_validate_rejects_inconsistent_workflows(mutate, message):
    with pytest.raises(ValueError, match=message):
        mutate(W).validate()
