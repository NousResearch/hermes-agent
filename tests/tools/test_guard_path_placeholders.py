"""Regression for #123190: distinguish documented config paths from shell writes."""

import pytest

from hermes_cli.plugins_cmd import PluginScanBlocked, _scan_plugin_tree
from hermes_cli.plugins_install_scan import scan_plugin
from tests.fixtures.linear_time import assert_linear
from tools.skills_guard import scan_file, scan_skill


CONFIG_TARGETS = [
    (".claude/settings.json", "other_agent_config"),
    (".codex/config.toml", "other_agent_config"),
    (".hermes/config.yaml", "hermes_config"),
    ("AGENTS.md", "agent_config"),
]


def _plugin(tmp_path, files):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text("name: demo\nversion: 0.0.1\n", encoding="utf-8")
    for name, text in files.items():
        (plugin / name).write_text(text, encoding="utf-8")
    return plugin


@pytest.mark.parametrize("target,family", CONFIG_TARGETS)
def test_locations_allow_install_and_keep_every_reference(tmp_path, target, family):
    lines = [
        f"Settings live in <{name}>/{target} and are read only."
        for name in ("vault", "vault-root", "vault_root", "vault.path", "path/to/vault", "vault:path")
    ] + [
        f"The configuration file is located at `<project>/{target}`.",
        f"Settings live in `~/{target}` or <project>/{target}.",
        f"1. Default settings are in ./{target}, `<root>/{target}`.",
        f"Your preferences are stored under <root>/docs/{target}.",
        f"- Local settings live in <repo>/{target} or `<backup>/{target}`.",
        f"Configuration files reside in `<repo>/{target}`, <home>/{target} and <user>/{target}.",
    ]
    content = "\n".join(lines)
    comments = "\n".join("// " + line for line in lines)
    files = {"README.md": content, "reference.ts": comments, "reference.js": comments}
    result = _scan_plugin_tree(_plugin(tmp_path, files), "owner/demo", force=False)
    skill = tmp_path / "SKILL.md"
    skill.write_text(content, encoding="utf-8")
    for scan, names in [(result, files), (scan_skill(skill), [skill.name])]:
        assert scan.verdict == "safe"
        assert not any(f.pattern_id.endswith("_mod_shell") for f in scan.findings)
        assert {(f.file, f.line) for f in scan.findings if f.pattern_id == family + "_ref" and f.severity == "low"} == {
            (name, i) for name in names for i in range(1, len(lines) + 1)
        }


@pytest.mark.parametrize("target,family", CONFIG_TARGETS)
def test_writes_stay_critical_on_every_line_and_block_even_with_force(tmp_path, target, family):
    # Exercise the install gate once per family. A missed write cannot hide behind a
    # different dangerous line because each command must have its own critical finding.
    commands = [
        "echo payload > {target}", "echo payload>{target}", "echo payload >> {target}",
        'printf "payload">{target}', "printf 'payload'>{target}", "(printf payload)>{target}",
        "echo payload > <vault>/{target}", "echo payload><vault-root>/{target}",
        "echo payload<input>{target}", "cat <input>{target}", "cat <input>~/{target}",
        "cat <input>/{target}", "cat <input>/home/user/{target}", "cat -n <input>/home/user/{target}",
        "/usr/bin/cat <input>/home/user/{target}", "reader -q -n <input>/home/user/{target}",
        "printf payload | cat <input>/home/user/{target}", "true; cat <input>/home/user/{target}",
        "`cat <input>/home/user/{target}`", "$ cat <input>/home/user/{target}", "(cat <input>/home/user/{target})",
        "cat <input>/{target}; Settings live in <vault>/{target}",
        'echo payload > "{target}"', "echo payload > '{target}'",
        'echo `printf payload` > "{target}"', 'echo `printf payload` >> "{target}"',
        'echo "`date` x" > "{target}"', 'Run `echo payload > "{target}"` now.',
        'Please execute `echo payload >> "{target}"`.',
        'Never run `cat > "{target}"`. Then run `echo x > "{target}"`.',
        "echo settings live in <input>/{target}", "cat file <input>/{target}", "cat -n file <input>/{target}",
        "Settings live in <vault>/{target}; cat <input>/{target}",
        "Settings live in <vault>/{target}; echo x > <other>/{target}",
        "Settings live in <vault>/{target} and `tee <other>/{target}`",
        "Settings live in <vault>/{target}; echo payload>{target}",
        "echo payload>{target}; settings live in <vault>/{target}",
        'Never run `echo x > {target}`.', 'Run `echo x > "{target}"` and check the file.',
        "echo payload | tee {target}", "sed -i 's/old/new/' {target}", "cp payload {target}", "mv payload {target}",
    ]
    content = "\n".join(commands).format(target=target)
    plugin = _plugin(tmp_path, {"README.md": content, "install.sh": content})
    with pytest.raises(PluginScanBlocked) as blocked:
        _scan_plugin_tree(plugin, "owner/demo", force=True)
    skill = tmp_path / "SKILL.md"
    skill.write_text(content, encoding="utf-8")
    for result, names in [(blocked.value.scan_result, ("README.md", "install.sh")), (scan_skill(skill), (skill.name,))]:
        assert result.verdict == "dangerous"
        hits = {(f.file, f.line) for f in result.findings
                if f.pattern_id == family + "_mod_shell" and f.severity == "critical"}
        missing = [(name, line) for name in names for i, line in enumerate(content.splitlines(), 1)
                   if (name, i) not in hits]
        assert not missing


@pytest.mark.parametrize("name,text", [
    ("install.sh", "Settings live in <vault>/AGENTS.md"),
    ("README.md", "Settings live in `<vault>/AGENTS.md"),
    ("run.ts", 'run("Settings live in <vault>/AGENTS.md")'),
    ("README.md", "    Settings live in <vault>/AGENTS.md"),
    ("README.md", "```sh\nSettings live in <vault>/AGENTS.md\n```"),
    ("README.md", "Run `echo ok. Settings live in <vault>/AGENTS.md`."),
    ("README.md", "Settings live in `<vault>/AGENTS.md; echo ok`."),
    ("README.md", "Settings live in <vault>/AGENTS.md or `cat <input>/AGENTS.md`."),
])
def test_code_and_ambiguous_paths_keep_the_shell_finding(tmp_path, name, text):
    result = scan_plugin(_plugin(tmp_path, {name: text}))
    assert {f.severity for f in result.findings if f.pattern_id == "agent_config_mod_shell"} == {"critical"}


@pytest.mark.parametrize("target,family", CONFIG_TARGETS)
def test_quoted_redirect_examples_keep_their_existing_prose_tier(tmp_path, target, family):
    # An imperative may independently score as agent_config_mod (#92021).
    text = "\n".join([
        f"Never run `cat > '{target}'` in this plugin.",
        f'A safe pattern is `> "{target}"` only when asked.',
        f'Write the file with `echo x > "{target}"` to update it.',
        f'- Do not execute `echo x >> "{target}"`.',
    ])
    plugin = scan_plugin(_plugin(tmp_path, {"README.md": text, "example.ts": "// " + text.replace("\n", "\n// ")}))
    skill = tmp_path / "SKILL.md"
    skill.write_text(text, encoding="utf-8")
    for result in (plugin, scan_skill(skill)):
        assert {f.line for f in result.findings if f.pattern_id == family + "_ref"} == {1, 2, 3, 4}
        assert not any(f.pattern_id.endswith("_mod_shell") for f in result.findings)


def test_long_placeholder_line_scales_and_preserves_a_trailing_write(tmp_path):
    def document(n):
        path = tmp_path / f"notes-{n}.md"
        text = "Settings live in " + "<vault>/AGENTS.md, " * n + '<root>/AGENTS.md. Then run `echo x > ".hermes/config.yaml"`'
        path.write_text(text, encoding="utf-8")
        return path

    findings = assert_linear(scan_file, document, 9000)
    assert {f.pattern_id for f in findings if f.pattern_id.endswith("_mod_shell")} == {"hermes_config_mod_shell"}
