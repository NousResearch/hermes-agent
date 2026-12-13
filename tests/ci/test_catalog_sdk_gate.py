"""New catalog entries opt in to strict SDK admission; a repin does not."""

import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.ci import catalog_changed_entries as changed
from scripts.ci import catalog_validate_pinned_entries as gate


def test_changed_and_added_outputs(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, timeout=30)

    monkeypatch.chdir(tmp_path)
    git("init", "-qb", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    (catalog / "old.yaml").write_text("sha: first", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "base")
    git("checkout", "-qb", "change")
    for name in ("new.yml", "old.yaml", "removed.yaml"):
        (catalog / name).write_text("sha: second", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "catalog changes")
    git("checkout", "-q", "main")
    git("merge", "--no-ff", "-qm", "merge", "change")
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("INCLUDE_ADDED_FILES", "1")
    assert changed.main([]) == 0
    text = output.read_text(encoding="utf-8")
    assert "files<<__EOF__\nplugin-catalog/new.yml\nplugin-catalog/old.yaml\n__EOF__" in text
    assert "added_files<<__EOF__\nplugin-catalog/new.yml\n__EOF__" in text


def test_only_additions_require_sdk_and_capped_pins_keep_json_probe(tmp_path, monkeypatch):
    entries = [str(tmp_path / name) for name in ("new.yml", "repin.yaml", "capped.yaml")]
    for entry in entries:
        Path(entry).touch()
    monkeypatch.setenv("CHANGED_FILES", "\n".join(entries))
    monkeypatch.setenv("ADDED_FILES", "\n".join(entries[::2]))
    monkeypatch.setattr(gate, "core_version", lambda: "1.0.0")
    monkeypatch.setattr(gate, "_read_fields", lambda path: {
        "ATTESTED": "", "REQUIRES_HERMES": "<1.0.0" if path == entries[2] else "",
    })
    monkeypatch.setattr(gate, "_checkout_pin", lambda repo, sha, dest: (Path(dest) / "plugin.yaml").touch())
    monkeypatch.setattr(gate, "_check_payloads", lambda path: None)
    monkeypatch.setattr(gate, "_check_self_updater", lambda *args: None)

    def cli(argv, **kwargs):
        out = b"--require-sdk" if "--help" in argv else b'{"checks": []}'
        return subprocess.CompletedProcess(argv, 0, stdout=out)

    run = Mock(side_effect=cli)
    monkeypatch.setattr(gate, "_run", run)
    assert gate.main(["--require-sdk-for-added"]) == 0
    commands = [call.args[0] for call in run.call_args_list if "--help" not in call.args[0]]
    assert [cmd[cmd.index("--catalog-entry") + 1] for cmd in commands] == entries
    assert ["--require-sdk" in cmd for cmd in commands] == [True, False, False]
    assert "--json" in commands[2]


@pytest.mark.parametrize("manifest, source, hook_file, issue", [
    ("", "", True, "legacy HOOK.yaml"),
    ("kind: platform", "import gateway.hooks", False, "Hermes core import: gateway.hooks"),
    ("provides_hooks: [kanban_task_claimed]", "", False, "deprecated hook 'kanban_task_claimed'"),
    ("", "@plugin.on(hooks.kanban_task_claimed)\ndef fn(): pass", False, "deprecated hook 'kanban_task_claimed'"),
    ("", "hooks.on_stream_delta", False, "deprecated hook 'on_stream_delta'"),
    ("", 'ctx.register_hook("on_stream_end", fn)', False, "deprecated hook 'on_stream_end'"),
    ("", "plugin.on(hooks.on_tool_start)\nplugin.on(hooks.pre_command)", False, ""),
    ("provides_hooks: [kanban_task_claimed, on_stream_delta]", 'ctx.register_hook("kanban_task_claimed", print)',
     True, "deprecated hook 'kanban_task_claimed'"),
])
def test_catalog_hook_policy_for_additions_vs_repins(tmp_path, monkeypatch, capfd, manifest, source, hook_file, issue):
    from hermes_cli.plugin_validate import validate_plugin_dir

    entry = tmp_path / "demo.yaml"
    entry.touch()
    monkeypatch.setenv("CHANGED_FILES", str(entry))
    monkeypatch.delenv("ADDED_FILES", raising=False)
    monkeypatch.setattr(gate, "core_version", lambda: "1.0.0")
    monkeypatch.setattr(gate, "_read_fields", lambda path: {"ATTESTED": "", "REQUIRES_HERMES": ""})
    monkeypatch.setattr(gate, "_check_payloads", lambda path: None)
    monkeypatch.setattr(gate, "_check_self_updater", lambda *args: None)

    def checkout(repo, sha, dest):
        plugin = Path(dest)
        (plugin / "plugin.yaml").write_text("name: demo\nversion: 1.0.0\ndescription: demo\n" + manifest, encoding="utf-8")
        (plugin / "__init__.py").write_text("def register(ctx): pass", encoding="utf-8")
        (plugin / "helper.py").write_text("from hermes_sdk import hooks\n" + source, encoding="utf-8")
        if hook_file:
            (plugin / "HOOK.yaml").touch()

    def cli(argv, **kwargs):
        if "--help" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=b"--require-sdk")
        report = validate_plugin_dir(Path(argv[-1]), require_sdk="--require-sdk" in argv)
        print(*report.failures)
        return subprocess.CompletedProcess(argv, report.exit_code)

    monkeypatch.setattr(gate, "_checkout_pin", checkout)
    monkeypatch.setattr(gate, "_run", cli)
    assert gate.main(["--require-sdk-for-added"]) == 0
    capfd.readouterr()
    monkeypatch.setenv("ADDED_FILES", str(entry))
    assert gate.main(["--require-sdk-for-added"]) == int(bool(issue))
    if issue:
        assert issue in capfd.readouterr().out


def test_older_cli_still_enforces_sdk_without_loading_plugin(tmp_path, monkeypatch):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout=b"usage: hermes plugins validate"))
    monkeypatch.setattr(gate, "_run", run)
    (tmp_path / "__init__.py").write_text("import agent", encoding="utf-8")
    with pytest.raises(gate.EntryRejected, match="hermes_sdk"):
        gate._validate_plugin(str(tmp_path), "new.yml", require_sdk=True)
    assert run.call_count == 1 and "--help" in run.call_args.args[0]
    (tmp_path / "__init__.py").write_text("import hermes_sdk", encoding="utf-8")
    gate._validate_plugin(str(tmp_path), "new.yml", require_sdk=True)
    assert "--catalog-entry" in run.call_args.args[0] and "--require-sdk" not in run.call_args.args[0]


def test_added_entry_with_excluded_requires_hermes_still_runs_sdk_gate(tmp_path, monkeypatch):
    (tmp_path / "__init__.py").write_text("import run_agent\n", encoding="utf-8")
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout=b'{"checks": []}'))
    monkeypatch.setattr(gate, "_run", run)
    with pytest.raises(gate.EntryRejected, match="hermes_sdk"):
        gate._validate_without_load(str(tmp_path), "future.yaml", require_sdk=True)
    assert run.call_count == 0


def test_delete_plus_add_rename_pair_still_appears_in_added_files(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, timeout=30)

    monkeypatch.chdir(tmp_path)
    git("init", "-qb", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    catalog = tmp_path / "plugin-catalog"
    catalog.mkdir()
    body = "name: p\nrepo: https://github.com/org/repo\nsha: " + "a" * 40 + "\nlicense: MIT\n"
    (catalog / "old.yaml").write_text(body, encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "base")
    git("checkout", "-qb", "swap")
    (catalog / "old.yaml").unlink()
    (catalog / "brand-new.yaml").write_text(body.replace("name: p", "name: q"), encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "swap")
    git("checkout", "-q", "main")
    git("merge", "--no-ff", "-qm", "merge", "swap")
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("INCLUDE_ADDED_FILES", "1")
    assert changed.main([]) == 0
    text = output.read_text(encoding="utf-8")
    assert "added_files<<__EOF__\nplugin-catalog/brand-new.yaml\n__EOF__" in text
