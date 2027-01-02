"""Offline profile update dispatch: a real distribution and a reviewed local copy."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hermes_cli import profile_distribution as dist
from hermes_cli.marketplace import lifecycle, ownership
from hermes_cli.marketplace.dependencies import Dependency
from hermes_cli.profile_cmd import cmd_profile
from hermes_cli.profiles_run_elsewhere import run_elsewhere_dir
from hermes_cli.subcommands.profile import build_profile_parser
from tools.skill_revocation import SkillRevoked


def update(*options, redirected=None):
    parser = argparse.ArgumentParser(prog="hermes")
    build_profile_parser(parser.add_subparsers(), cmd_profile=cmd_profile)
    args = parser.parse_args(["profile", "update", "Artist", *options])
    with (
        patch.object(sys.stdin, "isatty", return_value=redirected != "stdin"),
        patch.object(sys.stdout, "isatty", return_value=redirected != "stdout"),
    ):
        args.func(args)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail(prompt))
    return tmp_path


def source(root, version):
    folder = root / "source"
    folder.mkdir(exist_ok=True)
    (folder / dist.MANIFEST_FILENAME).write_text(
        f"name: studio\nversion: '{version}'\n", encoding="utf-8"
    )
    (folder / "SOUL.md").write_text(version, encoding="utf-8")
    return folder


def test_generic_update_preserves_its_prompt_and_options(root, monkeypatch, capsys):
    folder = source(root, "1.0")
    (folder / "config.yaml").write_text("model: shipped\n", encoding="utf-8")
    home = dist.install_distribution(str(folder), name="artist").target_dir
    (home / "config.yaml").write_text("model: local\n", encoding="utf-8")
    source(root, "2.0")
    answer = Mock(return_value="yes")
    monkeypatch.setattr("builtins.input", answer)
    update()
    answer.assert_called_once()
    assert str(folder) in capsys.readouterr().out
    assert (home / "SOUL.md").read_text() == "2.0"
    assert (home / "config.yaml").read_text() == "model: local\n"
    update("--yes", "--force-config")
    answer.assert_called_once()
    assert (home / "config.yaml").read_text() == "model: shipped\n"


@pytest.fixture
def market(root, monkeypatch):
    def stage(version, *, plugin=None):
        folder = source(root, version)
        if plugin:
            with (folder / dist.MANIFEST_FILENAME).open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(
                    f"plugins: [{{name: {plugin.name}, ref: '{plugin.ref}', required: false}}]\n"
                )
        manifest = dist.read_manifest(folder, catalog=True)
        assert manifest is not None
        return dist.stage_distribution(
            folder,
            target_dir=root / version,
            override_name="artist",
            reviewed_plugins=manifest.plugins,
            source="bundled:studio",
            revision=version,
            catalog_id="studio",
        ).target_dir

    live = stage("1.0")
    (live / "profile.yaml").write_text(
        "catalog_id: studio\ncatalog_version: '1.0'\n", encoding="utf-8"
    )
    lifecycle.record_install(live, live)
    (root / "profiles").mkdir(exist_ok=True)
    home = live.rename(root / "profiles" / "artist")
    plugin = Dependency("artist", "ink", "a" * 40, False, status="missing")
    candidate = stage("2.0", plugin=plugin)
    review = asdict(lifecycle.preview_update(home, candidate))
    review.update(can_apply=True, plugins=[plugin.to_dict()])

    # Stand in only at the catalog service boundary; exercise the real token and merge.
    def apply(key, name, *, expected_token):
        applied = lifecycle.apply_update(
            home, candidate, expected_token=expected_token
        )
        return {
            "name": name,
            "version": applied.version,
            "warnings": ["Check your local changes."],
        }

    service = SimpleNamespace(
        preview_market_update=Mock(return_value=review),
        apply_market_update=Mock(side_effect=apply),
    )
    monkeypatch.setitem(sys.modules, "hermes_cli.marketplace.updates", service)
    monkeypatch.setattr(
        dist, "update_distribution", lambda *a, **kw: pytest.fail("generic fallback")
    )
    return home, service, review


def test_confirm_exact_review_once(market, monkeypatch, capsys):
    home, service, review = market
    review["plugins"].append(
        Dependency("artist", "gone", "", False, status="not_found").to_dict()
    )

    def accept(prompt):
        output = capsys.readouterr().out
        assert all(
            s in output
            for s in (
                "artist",
                "studio",
                "1.0",
                "2.0",
                "SOUL.md",
                "config.yaml",
                "ink",
                "optional",
                f"ink @ {'a' * 40} (optional, missing)",
                "    gone (optional, not_found)",
                "Agents Marketplace",
            )
        )
        assert review["token"] not in output
        assert "artist" in prompt and "[y/N]" in prompt
        service.apply_market_update.assert_not_called()
        return "yes"

    monkeypatch.setattr("builtins.input", accept)
    update()
    service.preview_market_update.assert_called_once_with("studio", "artist")
    service.apply_market_update.assert_called_once_with(
        "studio", "artist", expected_token=review["token"]
    )
    assert (home / "SOUL.md").read_text() == "2.0"
    baseline = ownership.read_baseline(home)
    assert baseline and baseline.version == "2.0" and baseline.plugins == ("ink",)
    assert not (home / "plugins").exists()
    output = capsys.readouterr().out
    assert (
        output.count("Updated") == 1 and output.count("Check your local changes.") == 1
    )


@pytest.mark.parametrize(
    "descriptor", [None, "name: artist\nsource: edited-source", "[invalid"]
)
def test_receipt_routes_before_reading_descriptor(market, descriptor, capsys):
    home, service, _ = market
    manifest = home / dist.MANIFEST_FILENAME
    if descriptor is None:
        manifest.unlink()
        (home / ownership.RECEIPT).unlink()  # legacy profile.yaml alone
    else:
        manifest.write_text(descriptor, encoding="utf-8")
    service.preview_market_update.return_value = None
    update()
    service.preview_market_update.assert_called_once_with("studio", "artist")
    service.apply_market_update.assert_not_called()
    output = capsys.readouterr().out
    assert "No update" in output and "edited-source" not in output


@pytest.mark.parametrize(
    "problem", ["remote", "mismatched", "orphaned", "descriptor-only"]
)
def test_nonlocal_or_unverifiable_target_never_updates(market, problem):
    home, service, _ = market
    if problem == "remote":
        markers = run_elsewhere_dir(home.parent.parent)
        markers.mkdir()
        (markers / "artist.json").write_text('{"plugin":"remote"}', encoding="utf-8")
    elif problem == "descriptor-only":
        (home / ownership.RECEIPT).unlink()
        (home / "profile.yaml").unlink()
    else:
        (home / "profile.yaml").write_text(
            "catalog_id: other" if problem == "mismatched" else "{}"
        )
        (home / dist.MANIFEST_FILENAME).write_text(
            "name: artist\nsource: edited-source"
        )
    with pytest.raises(SystemExit) as exc:
        update()
    assert exc.value.code == 1
    service.preview_market_update.assert_not_called()
    service.apply_market_update.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    ["--force-config", "--yes", "stdin", "stdout", "rollback", "older", "blocked"],
)
def test_no_unreviewed_or_forced_update(market, reason, capsys):
    _, service, review = market
    if reason == "rollback":
        review["rollback"] = True
    elif reason == "older":
        review["version"] = "0.9"
    elif reason == "blocked":
        review["can_apply"] = False
    with pytest.raises(SystemExit) as exc:
        update(*([reason] if reason.startswith("--") else []), redirected=reason)
    assert exc.value.code == 1
    if reason.startswith("--"):
        service.preview_market_update.assert_not_called()
    service.apply_market_update.assert_not_called()
    output = capsys.readouterr()
    assert (
        "Agents Marketplace" in output.out + output.err and "Updated" not in output.out
    )


def test_required_plugin_needs_separate_candidate_setup(market, capsys):
    _, service, review = market
    review["plugins"] = [
        Dependency(
            "artist",
            "ink",
            "b" * 40,
            True,
            status="needs_consent",
            pending_capabilities=("write_files",),
            missing_env=("INK_KEY",),
        ).to_dict()
    ]
    with pytest.raises(SystemExit) as exc:
        update()
    assert exc.value.code == 1
    output = capsys.readouterr()
    assert all(
        s in output.out + output.err
        for s in (
            "ink",
            "required",
            "needs_consent",
            "INK_KEY",
            "write_files",
            "Agents Marketplace",
        )
    )
    service.apply_market_update.assert_not_called()


def test_decline_keeps_conflicts_and_warns_about_active_routines(
    market, monkeypatch, capsys
):
    _, service, review = market
    review.update(
        conflicts=["my-edit"],
        retired=["old-skill"],
        active_routines=["watch"],
        removed_dependencies=["old-plugin"],
        legacy=True,
        recovering=True,
    )
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    update()
    output = capsys.readouterr().out.lower()
    assert all(
        s in output
        for s in (
            "my-edit",
            "old-skill",
            "watch",
            "old-plugin",
            "legacy",
            "recover",
            "cancel",
        )
    )
    service.apply_market_update.assert_not_called()


ROUTINE = {
    "id": "watch",
    "name": "Watch",
    "active": True,
    "pauses": True,
    "can_keep": True,
    "before": {"prompt": "Old words", "schedule": "0 8 * * *"},
    "after": {"prompt": "New words\x1b[2K", "schedule": "*/5 * * * *"},
    "files": ("SOUL.md", "skills/watch/run\x1b[2K.py"),
}


@pytest.mark.parametrize("answer", ["", "y"])
def test_review_shows_a_changed_routine_and_asks_before_keeping_it_on(
    market, monkeypatch, capsys, answer
):
    _, service, review = market
    review["routines"] = [ROUTINE]
    service.apply_market_update.side_effect = None
    service.apply_market_update.return_value = {
        "name": "artist",
        "version": "2.0",
        "warnings": [],
    }
    monkeypatch.setattr(
        "builtins.input", lambda prompt: answer if "Keep the routine" in prompt else "y"
    )
    update()
    output = capsys.readouterr().out
    for text in (
        "Old words",
        "New words\\x1b[2K",
        "0 8 * * *",
        "*/5 * * * *",
        "Changed files it uses",
        "SOUL.md",
        "skills/watch/run\\x1b[2K.py",
        "This update pauses it",
    ):
        assert text in output
    choices = {"keep_running": ["watch"]} if answer else {}
    service.apply_market_update.assert_called_once_with(
        "studio", "artist", expected_token=review["token"], **choices
    )


def test_review_shows_where_a_routine_sends_its_results_now_and_after(
    market, monkeypatch, capsys
):
    _, service, review = market
    moved = {"before": {"delivery": "local"}, "after": {"delivery": "inbox"}}
    review["routines"] = [{**ROUTINE, **moved, "files": ()}]
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    update()
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    start = lines.index("Delivery now:")
    assert lines[start : start + 5] == [
        "Delivery now:",
        "local",
        "Delivery after the update:",
        "inbox",
        "It is on now. This update pauses it.",
    ]
    service.apply_market_update.assert_not_called()


@pytest.mark.parametrize("answer", ["", "y"])
def test_a_new_repository_gets_its_own_question(market, monkeypatch, capsys, answer):
    _, service, review = market
    review["source_change"] = {
        "old": "https://a.example/x",
        "new": "https://b.example/x",
    }
    service.apply_market_update.side_effect = None
    service.apply_market_update.return_value = {
        "name": "artist",
        "version": "2.0",
        "warnings": [],
    }
    monkeypatch.setattr(
        "builtins.input", lambda prompt: answer if "b.example" in prompt else "y"
    )
    update()
    output = capsys.readouterr().out
    assert (
        "now comes from https://b.example/x" in output
        and "came from https://a.example/x" in output
    )
    assert service.apply_market_update.called == bool(answer)
    if answer:
        assert service.apply_market_update.call_args.kwargs["accept_source"] is True


def test_changed_after_review_requires_new_review(market, monkeypatch, capsys):
    home, service, _ = market

    def edit(prompt):
        (home / "SOUL.md").write_text("local change")
        return "y"

    monkeypatch.setattr("builtins.input", edit)
    with pytest.raises(SystemExit) as exc:
        update()
    assert exc.value.code == 1
    service.apply_market_update.assert_called_once()
    assert (home / "SOUL.md").read_text() == "local change"
    output = capsys.readouterr()
    assert (
        "review again" in (output.out + output.err).lower()
        and "Updated" not in output.out
    )


@pytest.mark.parametrize(
    "error,notice",
    [
        (lifecycle.RecoveryRequired("untrusted detail"), "incomplete"),
        (ValueError("untrusted detail"), "cannot verify"),
        (SkillRevoked("untrusted detail"), "revoked"),
    ],
)
def test_unavailable_review_is_not_no_update(market, error, notice, capsys):
    _, service, _ = market
    service.preview_market_update.side_effect = error
    with pytest.raises(SystemExit) as exc:
        update()
    assert exc.value.code == 1
    output = capsys.readouterr().out.lower()
    assert (
        notice in output
        and "untrusted detail" not in output
        and "no update" not in output
    )
    service.apply_market_update.assert_not_called()


def test_wrong_copy_result_cannot_claim_success(market, monkeypatch, capsys):
    _, service, _ = market
    service.apply_market_update.side_effect = None
    service.apply_market_update.return_value = {
        "name": "other",
        "version": "2.0",
        "warnings": [],
    }
    monkeypatch.setattr("builtins.input", lambda prompt: "yes")
    with pytest.raises(SystemExit) as exc:
        update()
    assert exc.value.code == 1 and "Updated" not in capsys.readouterr().out


@pytest.mark.parametrize("field", ["catalog_id", "installed_version", "profile"])
def test_mismatched_review_stops_before_prompt(market, field, capsys):
    _, service, review = market
    target = review["plugins"][0] if field == "profile" else review
    target[field] = "different"
    with pytest.raises(SystemExit) as exc:
        update()
    assert exc.value.code == 1 and "review again" in capsys.readouterr().out.lower()
    service.apply_market_update.assert_not_called()
