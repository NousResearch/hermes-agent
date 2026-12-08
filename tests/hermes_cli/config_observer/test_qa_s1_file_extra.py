"""Independent QA regressions from the S1 review of 328af728 (F01/F05, file source), kept verbatim.

``test_qa_invalid_scalar_*`` and ``test_qa_diagnostics_*`` were RED on 328af728 (findings P1/P2):
a value the loader cannot build is a typed ``Unavailable``, and scalar aliases cannot amplify the
diagnostics. ``test_qa_managed_layer_uses_the_managed_view`` pins which view each layer expands against.
"""
from __future__ import annotations

import pytest

from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.model import Budget, Ready, Reason, Unavailable
from tests.hermes_cli.config_observer.support import context

INVALID_SCALARS = {
    "bad_date": "a: 2026-13-45\n",
    "bad_tz": "a: 2026-01-01T00:00:00+99:99\n",
    "int_digits_limit": "a: " + "9" * 5000 + "\n",
    "explicit_int": "api_key: !!int sk-qa-not-a-number\n",
    "explicit_float": "a: !!float abc\n",
    "unhashable_key": "? [[a, b], c]\n: v\n",
}


@pytest.mark.parametrize("name", sorted(INVALID_SCALARS))
def test_qa_invalid_scalar_is_a_typed_unavailable_never_an_exception(tmp_path, name):
    (tmp_path / "config.yaml").write_text(INVALID_SCALARS[name], encoding="utf-8")
    outcome = acquire_file(context(tmp_path))  # must not raise
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.USER_INVALID
    assert "sk-qa" not in repr(outcome)


@pytest.mark.parametrize("name", sorted(INVALID_SCALARS))
def test_qa_invalid_managed_scalar_is_a_typed_unavailable(tmp_path, name):
    home, managed = tmp_path / "h", tmp_path / "m"
    home.mkdir()
    managed.mkdir()
    (managed / "config.yaml").write_text(INVALID_SCALARS[name], encoding="utf-8")
    outcome = acquire_file(context(home, managed_dir=managed))
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.MANAGED_INVALID


def test_qa_diagnostics_are_bounded_by_the_budget_under_scalar_aliases(tmp_path):
    budget = Budget(max_bytes=64 * 1024, max_nodes=5_000, max_depth=64, max_aliases=64)
    s = "${UNSET_QA}" * 400
    text = f"s: &s '{s}'\nl: [" + ", ".join(["*s"] * 800) + "]\n"
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    outcome = acquire_file(context(tmp_path, budget=budget))
    # 7.6 KB of input within every budget dimension must not yield >300k diagnostic objects.
    assert isinstance(outcome, Unavailable) or len(outcome.snapshot.diagnostics) <= budget.max_nodes


def test_qa_managed_layer_uses_the_managed_view(tmp_path):
    home, managed = tmp_path / "h", tmp_path / "m"
    home.mkdir()
    managed.mkdir()
    (home / "config.yaml").write_text("display:\n  u: ${QA_V}\n", encoding="utf-8")
    (managed / "config.yaml").write_text("display:\n  m: ${QA_V}\n", encoding="utf-8")
    out = acquire_file(context(home, managed_dir=managed, user_env={"QA_V": "user-view"},
                               managed_env={"QA_V": "managed-view"}))
    assert isinstance(out, Ready)
    assert dict(out.snapshot.document["display"]) == {"u": "user-view", "m": "managed-view"}
