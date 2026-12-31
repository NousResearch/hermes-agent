"""Package-runner readings for the ``approvals.deny`` projections.

``npx``, ``bunx``, ``uvx``, ``pnpm dlx``, ``yarn dlx`` and ``pipx run`` fetch a package and run it, so a rule
``npx sketchy-tool *`` names the package. A version pin (``sketchy-tool@1``, ``pkg==1.0``) and the runner's own
options (``-y``, ``--python 3.12``) do not change which package runs: these readings leave them out.

Finding the package means knowing which options take a value, so each runner has its option table, copied from
``npm help config`` and each tool's ``--help``. An option in neither list is read both ways. The package's own
arguments are never touched.
"""

import re
from typing import NamedTuple

from approval.detection.parser_budget import charge


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


class _Runner(NamedTuple):
    """One runner's options, without their dashes."""
    switches: frozenset[str]  # take no value
    values: frozenset[str]  # take one
    packages: frozenset[str]  # take a package spec
    scripts: frozenset[str] = frozenset()  # take a shell string the runner runs
    subcommand: str = ""


_PNPM = _Runner(
    _names("v version c shell-mode y yes ignore-workspace color no-progress stream aggregate-output use-stderr "
           "r recursive w workspace-root fail-if-no-match include-workspace-root sort reverse parallel h help s silent"),
    _names("allow-build cpu os libc C dir store-dir state-dir npmrc-auth-file userconfig workspace-packages registry "
           "https-proxy http-proxy no-proxy reporter loglevel F filter filter-prod test-pattern "
           "changed-files-ignore-pattern workspace-concurrency"),
    _names("package"))

PACKAGE_RUNNERS = {
    "npx": _Runner(
        _names("a all allow-same-version allow-scripts-pending allow-scripts-pin always-spawn audit bin-links browser "
               "bypass-2fa color commit-hooks d dd ddd dangerously-allow-all-scripts desc description dev "
               "diff-ignore-all-space diff-name-only diff-no-prefix diff-text dry-run engine-strict expect-results "
               "f force foreground-scripts format-package-lock fund g git-tag-version global global-style h H help "
               "if-present ignore-existing ignore-scripts include-attestations include-staged include-workspace-root "
               "init-private install-links iwr json l legacy-bundling legacy-peer-deps link local long no no-install "
               "offline omit-lockfile-registry-resolved optional package-lock package-lock-only packages-all "
               "parseable porcelain prefer-dedupe prefer-offline prefer-online production progress provenance q quiet "
               "read-only readonly rebuild-bundle s S B D E O P save save-bundle save-dev save-exact save-optional "
               "save-peer save-prod shell-auto-fallback shrinkwrap sign-git-commit sign-git-tag silent "
               "strict-allow-scripts strict-peer-deps strict-ssl timing unicode update-notifier usage v verbose "
               "version versions workspaces workspaces-update ws y yes"),
        _names("_auth access allow-directory allow-file allow-git allow-remote allow-scripts also audit-level auth-type "
               "before C ca cache cache-max cache-min cafile cert cidr cpu depth diff diff-dst-prefix diff-src-prefix "
               "diff-unified editor enjoy-by expect-result-count expires fetch-retries fetch-retry-factor "
               "fetch-retry-maxtimeout fetch-retry-mintimeout fetch-timeout git globalconfig heading https-proxy "
               "include init-author-email init-author-name init-author-url init-license init-module init-type "
               "init-version init.author.email init.author.name init.author.url init.license init.module init.version "
               "install-strategy key L libc local-address location lockfile-version loglevel logs-dir logs-max m "
               "maxsockets message min-release-age min-release-age-exclude n name node-arg node-gyp node-options "
               "noproxy npm omit only orgs orgs-permission os otp pack-destination packages "
               "packages-and-scopes-permission password prefix preid provenance-file proxy reg registry "
               "replace-registry-host save-prefix sbom-format sbom-type scope scopes script-shell searchexclude "
               "searchlimit searchopts searchstaleness shell tag tag-version-prefix token-description umask "
               "user-agent userconfig viewer w which workspace"),
        _names("p package"), scripts=_names("c call")),
    "bunx": _Runner(
        _names("bun no-install use-system-ca use-openssl-ca use-bundled-ca trust ignore-scripts verbose silent y yes"),
        _names("cwd env-file minimum-release-age registry ca cafile"), _names("p package")),
    "uvx": _Runner(
        _names("isolated lfs V version no-index U upgrade no-sources reinstall compile-bytecode no-build-isolation "
               "no-build no-binary require-build-hashes n no-cache refresh managed-python no-python-downloads q quiet "
               "v verbose system-certs native-tls offline no-progress no-config h help"),
        _names("with-requirements c constraints b build-constraints overrides env-file python-platform torch-backend "
               "index default-index i index-url extra-index-url f find-links index-strategy keyring-provider "
               "P upgrade-package upgrade-group resolution prerelease prerelease-package fork-strategy exclude-newer "
               "exclude-newer-package no-sources-package reinstall-package link-mode C config-setting "
               "config-settings-package no-build-isolation-package no-build-package no-binary-package cache-dir "
               "refresh-package p python color allow-insecure-host directory project config-file"),
        _names("from w with with-editable")),
    "pnpx": _PNPM,
    "pnpm": _PNPM._replace(subcommand="dlx"),
    "yarn": _Runner(_names("q quiet h help"), _names("cwd"), _names("p package"), subcommand="dlx"),
    "pipx": _Runner(
        _names("h help quiet q verbose v skip-maintenance global no-cache refresh no-path-check path pypackages "
               "fetch-missing-python system-site-packages editable e version"),
        _names("python-args python fetch-python index-url i pip-args cooldown backend"),
        _names("with spec"), subcommand="run"),
}

# `tool@1.2.3`, `@scope/tool@latest`, `pkg==1.0`, `pkg[extra]>=2`, `pkg @ https://...`, `pkg; marker`: the name
# comes first, except in npm's `alias@npm:tool@1`.
_PINNED_RE = re.compile(r"(?:\S+?@npm:)?(@[^/@\s]+/[^@\s]+|[A-Za-z0-9][\w.-]*)(?:\[[^\]]*\])?(?:\s*[@=~!<>;].*)?", re.DOTALL)


def _unpinned(spec: str) -> str:
    match = _PINNED_RE.fullmatch(spec)
    return match[1] if match else spec


def _kind(runner: _Runner, name: str) -> str:
    """Which list of *runner* holds the option *name*; ``--no-x`` is a switch for any ``x``. "" when none does."""
    for kind in ("packages", "scripts", "values", "switches"):
        if name in getattr(runner, kind):
            return kind
    return "switches" if name.startswith("no-") and _kind(runner, name[3:]) else ""


def _read_option(runner: _Runner, token: str) -> tuple[str, str | None]:
    """(kind of the option *token*, the value attached to it): `--yes=true`, `-p3.12`, `-qp`."""
    name, equals, value = token.lstrip("-").partition("=")
    kind = _kind(runner, name)
    if kind or equals or token.startswith("--"):
        return kind, value if equals else None
    for at, letter in enumerate(name):  # a cluster of short options: the first that takes a value ends it
        # npx reads only a lone `-p` as --package; npm's own `-p`, in a cluster, is a switch.
        kind = "switches" if letter == "p" and runner is PACKAGE_RUNNERS["npx"] else _kind(runner, letter)
        if kind != "switches":
            return kind, name[at + 1:] or None if kind else None
    return "switches", None


def package_runner_readings(name: str, args: list[str]) -> tuple[list[str], list[str]]:
    """(the command lines a deny rule may name this run by, the shell strings it runs) of the command *name*
    with *args*; both empty when it runs no package. The command lines carry no pins: one with every runner
    option, one with those naming a package, one for each of those alone, one with none."""
    name = name.lower()
    runner = PACKAGE_RUNNERS.get(name)
    if runner is None:
        return [], []
    awaited, head = runner.subcommand, f"{name} {runner.subcommand}".strip()
    written: list[str] = []
    packaged: list[str] = []
    specs: list[tuple[str, str]] = []  # each option naming packages, with each package it names
    lines: list[str] = []
    scripts: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if awaited and token == awaited:
            awaited = ""
            index += 1
            continue
        if token == "--" or not token.startswith("-"):
            index += token == "--"
            break
        kind, value = _read_option(runner, token)
        index += 1
        following = args[index] if index < len(args) else "-"
        separate = value is None and kind != "switches" and (
            bool(kind) or not following.startswith("-") and following != awaited)
        if separate and not kind and not awaited:  # in no list: *following* may be the package itself
            lines.append(" ".join([head, _unpinned(following), *args[index + 1:]]))
            charge(len(lines[-1]))
        if separate:
            value = following
            index += 1
        option = token if separate or not value else token.removesuffix(value)
        shown = _unpinned(value) if value and kind == "packages" else value or ""
        words = [option, shown] if separate else [option + shown]
        written += words
        if kind in ("packages", "scripts"):
            packaged += words
        if kind == "packages" and value:
            specs += [(option.removesuffix("="), _unpinned(part)) for part in value.split(",")]
        if kind == "scripts" and value:
            scripts.append(value)
    if awaited:
        return [], []
    package, rest = args[index:index + 1], args[index + 1:]
    if package and any(map(str.isspace, package[0])):
        scripts.append(" ".join([*package, *rest]))  # `pnpm dlx -c 'tool@1 run'`
    run = [*map(_unpinned, package), *rest]
    charge(len(specs) * sum(map(len, run)))
    lines += [" ".join([head, *options, *run]) for options in (written, packaged, *specs, *([[]] if run else []))]
    return list(dict.fromkeys(lines)), [text for script in scripts for text in (script, f"{head} {script}")]
