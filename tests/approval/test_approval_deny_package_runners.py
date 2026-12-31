"""``approvals.deny`` rules that name a package match it however the runner is told to fetch it.

``npx sketchy-tool *`` names the package: a version pin or an option of the runner itself does not make it
another command. Option tables come from each tool's own help. Commands are only matched here, never run.
"""
import pytest

from approval import context as approval_context
from approval import floors


@pytest.fixture
def match(monkeypatch):
    def _match(rule: str, command: str) -> bool:
        monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "deny": [rule]})
        return floors._match_user_deny_rule(command) == rule
    return _match


@pytest.mark.parametrize(("rule", "commands"), [
    ("npx sketchy-tool *", [
        "npx sketchy-tool@1.2.3 run", "npx sketchy-tool@latest run", "sudo npx sketchy-tool@1 run",
        "true && /usr/local/bin/npx sketchy-tool@1 run"]),
    ("npx @scope/tool *", ["npx @scope/tool@1 run"]),
    ("bunx sketchy-tool *", ["bunx sketchy-tool@1 run"]),
    ("pnpx sketchy-tool *", ["pnpx sketchy-tool@1 run"]),
    ("pnpm dlx sketchy-tool *", ["pnpm dlx sketchy-tool@1 run"]),
    ("yarn dlx sketchy-tool *", ["yarn dlx sketchy-tool@1 run"]),
    ("uvx evil-pkg *", ["uvx evil-pkg==1.0 run", "uvx evil-pkg@latest run", "uvx 'evil-pkg[extra] >= 2' run",
                      "uvx \"evil-pkg; python_version > '3'\" run"]),
    ("pipx run evil-pkg *", ["pipx run evil-pkg==1.0 run"]),
])
def test_version_pin(match, rule, commands):
    assert [c for c in commands if not match(rule, c)] == []


@pytest.mark.parametrize(("rule", "commands"), [
    ("npx sketchy-tool *", [
        "npx -y sketchy-tool@1 run", "npx --yes=true sketchy-tool@1 run", "npx --yes=false sketchy-tool run",
        "npx -yq sketchy-tool@1 run", "npx --no-prefer-offline sketchy-tool@1 run", "npx -- sketchy-tool@1 run"]),
    ("npx -y sketchy-tool *", ["npx -y sketchy-tool@1 run"]),  # a rule that spells the option out
    ("bunx sketchy-tool *", ["bunx --bun sketchy-tool@1 run"]),
    ("pnpm dlx sketchy-tool *", ["pnpm dlx -y sketchy-tool@1 run", "pnpm --silent dlx sketchy-tool@1 run"]),
    ("yarn dlx sketchy-tool *", ["yarn dlx --quiet sketchy-tool@1 run"]),
    ("uvx evil-pkg *", ["uvx --isolated --no-env-file evil-pkg==1.0 run"]),
    ("pipx run evil-pkg *", ["pipx run --no-cache evil-pkg==1.0 run"]),
])
def test_option_without_a_value(match, rule, commands):
    assert [c for c in commands if not match(rule, c)] == []


@pytest.mark.parametrize(("rule", "runner", "options", "package"), [
    ("npx sketchy-tool *", "npx", ["--cache /tmp/c", "--registry https://r", "-w pkgs/a", "--loglevel error"],
     "sketchy-tool@1"),
    ("bunx sketchy-tool *", "bunx", ["--cwd /tmp", "--registry https://r", "--env-file .env"], "sketchy-tool@1"),
    ("pnpm dlx sketchy-tool *", "pnpm dlx", ["--registry https://r", "-C /tmp", "--allow-build esbuild"],
     "sketchy-tool@1"),
    ("yarn dlx sketchy-tool *", "yarn dlx", ["-p typescript"], "sketchy-tool@1"),
    ("uvx evil-pkg *", "uvx", ["--python 3.12", "-p 3.12", "--index-url https://p/simple", "--with rich", "-qp 3.12"],
     "evil-pkg==1.0"),
    ("pipx run evil-pkg *", "pipx run", ["--python python3.12", "--index-url https://p", "--pip-args --pre"],
     "evil-pkg==1.0"),
])
def test_option_with_a_value(match, rule, runner, options, package):
    spellings = [*options, *(o.replace(" ", "=", 1) for o in options if o.startswith("--"))]
    missed = [o for o in spellings if not match(rule, f"{runner} {o} {package} run")]
    assert missed == []


@pytest.mark.parametrize("command", [
    "npx -y \\\n  sketchy-tool@1 run", "npx -y sketchy-\\\ntool@1 run", "npx -y 2>/dev/null sketchy-tool@1 run",
    "npx >out.log sketchy-tool@1 run", "npx sketchy-tool@1 >out.log", "npx -yp sketchy-tool@1 run",
    "npx alias@npm:sketchy-tool@1 run",
])
def test_line_breaks_redirections_and_npm_spellings(match, command):
    assert match("npx sketchy-tool *", command)


def test_option_in_no_table_is_read_with_and_without_a_value(match):
    assert match("uvx evil-pkg *", "uvx --added-later 3 evil-pkg==1.0 run")
    assert match("uvx evil-pkg *", "uvx --added-later evil-pkg==1.0 run")


@pytest.mark.parametrize(("rule", "commands"), [
    ("npx -p sketchy-tool *", ["npx -p sketchy-tool@1 -c 'sketchy-tool run'", "npx -y -p sketchy-tool@1 other run"]),
    ("npx --package=sketchy-tool *", ["npx --package=sketchy-tool@1 other run"]),
    ("uvx --from evil-pkg *", ["uvx --python 3.12 --from evil-pkg==1.0 evil run"]),
    ("uvx --with evil-pkg *", ["uvx --with rich==13,evil-pkg tool run", "uvx --with=rich,evil-pkg==1 tool run"]),
    ("pipx run --spec evil-pkg *", ["pipx run --spec evil-pkg==1.0 evil run"]),
])
def test_option_naming_the_package(match, rule, commands):
    assert [c for c in commands if not match(rule, c)] == []


def test_shell_string_the_runner_runs(match):
    assert match("npx sketchy-tool *", "npx -c 'sketchy-tool@1 run'")
    assert match("pnpm dlx sketchy-tool *", "pnpm dlx -c 'sketchy-tool@1 run'")
    assert match("git push *", "npx --call='git push origin main'")


def test_runner_name_in_any_case(match):
    assert match("npx sketchy-tool *", "NPX -y sketchy-tool@1 run")


@pytest.mark.parametrize(("rule", "commands"), [
    ("npx sketchy-tool *", [
        "npx tsc", "npm install lodash", "npm install sketchy-tool@1", "uvx ruff check", "npx other-tool@1 run",
        "npx sketchy-tool-extra@1 run", "npx --cache sketchy-tool tsc run", "npx tsc > sketchy-tool run", "npx tsc sketchy-tool run",
        "echo 'npx sketchy-tool@1 run'"]),
    ("pnpm dlx sketchy-tool *", ["pnpm install sketchy-tool@1", "pnpm exec sketchy-tool run"]),
    ("npx sketchy-tool --to ab", ["npx sketchy-tool@1 --to ab@c"]),  # the package's own arguments stay whole
])
def test_other_commands_stay_allowed(match, rule, commands):
    assert [c for c in commands if match(rule, c)] == []
