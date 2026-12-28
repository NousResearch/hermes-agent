"""Unit tests for scripts/ci/desktop_core_deflake.py."""

from __future__ import annotations

import json

import pytest

from scripts.ci import desktop_core_deflake as deflake


def test_core_e2e_deflake_selects_sorted_existing_touched_specs():
    entries = deflake.parse_changed_files([
        "apps/desktop/e2e/core/no-idle-reap.spec.ts\t\tmodified",
        "apps/desktop/e2e/core/boot-lifecycle.spec.ts\t\tadded",
        "apps/desktop/e2e/core/new-name.spec.ts\tapps/desktop/e2e/core/old-name.spec.ts\trenamed",
        "apps/desktop/e2e/core/boot-lifecycle.spec.ts\t\tmodified",
    ])
    selection = deflake.select_core_e2e_deflake_specs(entries, event_name="pull_request")
    assert selection.enabled is True
    assert selection.skipped_reason == ""
    assert selection.touched_count == 3
    assert selection.specs == (
        "apps/desktop/e2e/core/boot-lifecycle.spec.ts",
        "apps/desktop/e2e/core/new-name.spec.ts",
        "apps/desktop/e2e/core/no-idle-reap.spec.ts",
    )
    outputs = deflake.deflake_outputs(selection)
    assert outputs["desktop_core_deflake"] == "true"
    assert json.loads(outputs["desktop_core_deflake_specs"]) == list(selection.specs)


def test_core_e2e_deflake_ignores_deleted_unit_tests_helpers_and_other_suites():
    entries = deflake.parse_changed_files([
        "apps/desktop/e2e/core/deleted.spec.ts\t\tremoved",
        "apps/desktop/e2e/core/unchanged.spec.ts\t\tunchanged",
        "apps/desktop/e2e/core/process-census.unit.test.ts\t\tmodified",
        "apps/desktop/e2e/core/harness.ts\t\tmodified",
        "apps/desktop/e2e/core/README.md\t\tmodified",
        "apps/desktop/e2e/chat.spec.ts\t\tadded",
        "apps/desktop/e2e/update/app-update.spec.ts\t\tmodified",
        "apps/desktop/e2e/moved-out.spec.ts\tapps/desktop/e2e/core/old-core.spec.ts\trenamed",
        "apps/desktop/e2e/core/nested/sub.spec.ts\t\tadded",
        "apps/desktop/e2e/core/bell\x07.spec.ts\t\tadded",
    ])
    selection = deflake.select_core_e2e_deflake_specs(entries, event_name="pull_request")
    assert selection.enabled is False
    assert selection.specs == ()
    assert selection.skipped_reason == ""
    assert deflake.deflake_outputs(selection) == {
        "desktop_core_deflake": "false",
        "desktop_core_deflake_specs": "",
    }


def test_core_e2e_deflake_selects_specs_named_with_a_leading_dash_or_a_space():
    """Both reach Playwright as anchored filters under e2e/core/, so neither may skip the gate."""
    entries = deflake.parse_changed_files([
        "apps/desktop/e2e/core/-boot.spec.ts\t\tadded",
        "apps/desktop/e2e/core/first chat.spec.ts\t\tmodified",
    ])
    selection = deflake.select_core_e2e_deflake_specs(entries, event_name="pull_request")
    assert selection.specs == (
        "apps/desktop/e2e/core/-boot.spec.ts",
        "apps/desktop/e2e/core/first chat.spec.ts",
    )


def test_parse_changed_files_keeps_spaces_in_git_paths():
    """Trimming a field would turn a different filename into a matching core spec."""
    entries = deflake.parse_changed_files([
        "apps/desktop/e2e/core/helpers.spec.ts \t\tModified ",
        " apps/desktop/e2e/core/new.spec.ts\tapps/desktop/e2e/core/old.spec.ts \trenamed",
    ])
    assert [(e.path, e.previous_path, e.status) for e in entries] == [
        ("apps/desktop/e2e/core/helpers.spec.ts ", None, "modified"),
        (" apps/desktop/e2e/core/new.spec.ts", "apps/desktop/e2e/core/old.spec.ts ", "renamed"),
    ]
    assert not deflake.select_core_e2e_deflake_specs(entries, event_name="pull_request").enabled


@pytest.mark.parametrize(
    ("event_name", "release"),
    [
        ("push", False),
        ("workflow_dispatch", False),
        ("workflow_call", False),
        ("workflow_call", True),
        ("pull_request", True),
        ("", False),
    ],
)
def test_core_e2e_deflake_is_empty_on_non_pr_and_release_events(event_name, release):
    entries = deflake.parse_changed_files([
        "apps/desktop/e2e/core/boot-lifecycle.spec.ts\t\tmodified",
    ])
    selection = deflake.select_core_e2e_deflake_specs(
        entries, event_name=event_name, release=release,
    )
    assert selection.enabled is False
    assert selection.specs == ()
    assert selection.skipped_reason == ""


def test_core_e2e_deflake_cap_and_over_cap_notice_and_summary(tmp_path, monkeypatch, capsys):
    at_cap = deflake.parse_changed_files([
        f"apps/desktop/e2e/core/spec-{i}.spec.ts\t\tmodified"
        for i in range(deflake.MAX_CORE_E2E_DEFLAKE_SPECS)
    ])
    selected = deflake.select_core_e2e_deflake_specs(at_cap, event_name="pull_request")
    assert selected.enabled is True
    assert len(selected.specs) == deflake.MAX_CORE_E2E_DEFLAKE_SPECS

    over_cap = deflake.parse_changed_files([
        f"apps/desktop/e2e/core/spec-{i}.spec.ts\t\tmodified"
        for i in range(deflake.MAX_CORE_E2E_DEFLAKE_SPECS + 1)
    ])
    skipped = deflake.select_core_e2e_deflake_specs(over_cap, event_name="pull_request")
    assert skipped.enabled is False
    assert skipped.specs == ()
    assert skipped.touched_count == deflake.MAX_CORE_E2E_DEFLAKE_SPECS + 1
    assert deflake.deflake_outputs(skipped) == {
        "desktop_core_deflake": "false",
        "desktop_core_deflake_specs": "",
    }

    gh_summary = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(gh_summary))
    deflake.report_deflake_selection(skipped)

    stdout = capsys.readouterr().out
    assert f"::notice::PR touched {deflake.MAX_CORE_E2E_DEFLAKE_SPECS + 1} Desktop core E2E specs" in stdout
    summary = gh_summary.read_text(encoding="utf-8")
    assert "Desktop core E2E PR deflake" in summary
    assert f"cap: {deflake.MAX_CORE_E2E_DEFLAKE_SPECS}" in summary
    assert "--repeat-each=5 --retries=0" in summary


def test_core_e2e_deflake_compare_api_cap_skips_with_notice_only_when_core_spec_seen():
    docs_only = deflake.parse_changed_files([f"docs/page-{i}.md\t\tmodified" for i in range(deflake.COMPARE_FILE_CAP)])
    silent = deflake.select_core_e2e_deflake_specs(docs_only, event_name="pull_request")
    assert silent.enabled is False
    assert silent.skipped_reason == ""

    with_core = deflake.parse_changed_files([
        "apps/desktop/e2e/core/boot-lifecycle.spec.ts\t\tmodified",
        *[f"docs/page-{i}.md\t\tmodified" for i in range(deflake.COMPARE_FILE_CAP - 1)],
    ])
    capped = deflake.select_core_e2e_deflake_specs(with_core, event_name="pull_request")
    assert capped.enabled is False
    assert capped.specs == ()
    assert str(deflake.COMPARE_FILE_CAP) in capped.skipped_reason
