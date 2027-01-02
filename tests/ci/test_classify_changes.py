"""Tests for scripts/ci/classify_changes.py.

Check some common patterns of file modifications and the CI lanes they should run.
We should always fail open. We may run a lane we didn't need, never skip one a
change could have broken.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "classify_changes.py"
_spec = importlib.util.spec_from_file_location("classify_changes", _PATH)
if _spec is None or _spec.loader is None:
    raise ImportError("Failed to load classify_changes.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
classify = _mod.classify
pull_request_changed_files = _mod.pull_request_changed_files
pull_request_labels = _mod.pull_request_labels
main = _mod.main

DEFAULT = {
    "python": True,
    "python_prod": True,
    "frontend": True,
    "docker": True,
    "docker_meta": True,
    "nix": True,
    "e2e": True,
    "e2e_upgrade": True,
    "e2e_desktop_core": True,
    "e2e_desktop_update": True,
    "site": True,
    "scan": True,
    "deps": True,
    "uv_lock": True,
    "npm_lock": True,
    "bootstrap": True,
    "desktop_updater": True,
    "windows_arm64": True,
    "rust": True,
    "remote_backends": True,
    "catalog": True,
    "plugin_catalog": True,
    "agent_catalog": True,
}

SLOW_LANES = {"docker", "nix", "e2e", "e2e_upgrade", "e2e_desktop_core", "e2e_desktop_update"}


def _lanes(python=False, frontend=False, site=False, scan=False, deps=False, uv_lock=False, npm_lock=False, bootstrap=False, desktop_updater=False, windows_arm64=False, rust=False, docker_meta=False, python_prod=None, nix=False, docker=None, e2e=False, e2e_upgrade=False, e2e_desktop_core=False, e2e_desktop_update=False, remote_backends=False, catalog=False, plugin_catalog=False, agent_catalog=False) -> dict[str, bool]:
    # python_prod tracks python except for tests-only diffs; default it to
    # python so the majority of cases don't need to spell it out.
    #
    # The slow lanes (docker, nix, the E2E suites) are off unless the case
    # names them: an ordinary product change reaches them on main, not on
    # the PR. Docker meta files are docker-lane paths, so docker follows
    # docker_meta unless the case says otherwise.
    _python_prod = python if python_prod is None else python_prod
    return {
        "python": python,
        "python_prod": _python_prod,
        "docker": docker_meta if docker is None else docker,
        "nix": nix,
        "e2e": e2e,
        "e2e_upgrade": e2e_upgrade,
        "e2e_desktop_core": e2e_desktop_core,
        "e2e_desktop_update": e2e_desktop_update,
        "frontend": frontend,
        "docker_meta": docker_meta,
        "site": site,
        "scan": scan,
        "deps": deps,
        "uv_lock": uv_lock,
        "npm_lock": npm_lock,
        "bootstrap": bootstrap,
        "desktop_updater": desktop_updater,
        "windows_arm64": windows_arm64,
        "rust": rust,
        "remote_backends": remote_backends,
        "catalog": catalog,
        "plugin_catalog": plugin_catalog,
        "agent_catalog": agent_catalog,
    }


CASES = {
    "SDK declarations drive the public reference": (["hermes_sdk/plugin.py"], _lanes(python=True, site=True, scan=True)),
    # The reference also renders classes the SDK re-exports, and reads its module list from this file.
    "SDK event sources → site": (["hermes_cli/plugin_events.py"], _lanes(python=True, site=True, scan=True)),
    "revoked skills list → python + the site lane's feed validation": (
        ["hermes_cli/data/revoked-skills.json"], _lanes(python=True, site=True)),
    "SDK module list → site": (["hermes_cli/data/plugin_api.json"], _lanes(python=True, site=True)),
    # source_build runs it on every source update, and the Desktop build steps
    # through the same compilers (tests/ci/test_update_ci_routing.py).
    "shared JS builder → frontend + both update suites": (
        ["scripts/build/web.mjs"],
        _lanes(python=True, frontend=True, e2e_upgrade=True, e2e_desktop_update=True, docker=True),
    ),
    # The desktop build imports it and its JS tests judge every pattern RegExp compiles.
    "shared build data → frontend + both update suites": (
        ["scripts/build/transient-failures.json"],
        _lanes(python=True, python_prod=True, frontend=True, e2e_upgrade=True, e2e_desktop_update=True,
               docker=True),
    ),
    # The image builds the Webapp through this recipe; Desktop sources do not route to docker.
    "webapp build recipe → docker": (
        ["apps/desktop/scripts/build-webapp.mjs"],
        _lanes(frontend=True, e2e_upgrade=True, e2e_desktop_core=True, e2e_desktop_update=True, docker=True),
    ),
    "root JS tests → frontend": (["tests-js/product-builders.test.mjs"], _lanes(python=True, frontend=True)),
    # The bridge's node --test suites run in the JS & TS job (js-tests.yml).
    "whatsapp bridge → frontend": (
        ["scripts/whatsapp-bridge/bridge_helpers.js"], _lanes(python=True, frontend=True),
    ),
    "whatsapp adapter → frontend": (
        ["plugins/platforms/whatsapp/adapter.py"], _lanes(python=True, frontend=True, scan=True),
    ),
    # web/src/plugins/kanban-ime.test.ts runs the shipped bundle.
    "kanban dashboard bundle → frontend": (
        ["plugins/kanban/dashboard/dist/index.js"], _lanes(python=True, frontend=True),
    ),
    "docs-only → nothing heavy": (["README.md", "docs/guide.md"], _lanes()),
    "python source → python": (["run_agent.py"], _lanes(python=True, scan=True)),
    # pyproject.toml declares the pytest markers the OS lanes select on, so it
    # also re-arms the desktop_updater integration tests (fail-open).
    # The dependency manifests are inputs to the image, the flake and every
    # install, so they start those slow lanes on the PR itself.
    "dep manifest → python": (
        ["pyproject.toml"],
        _lanes(python=True, scan=True, deps=True, uv_lock=True, desktop_updater=True, windows_arm64=True, docker=True, nix=True, e2e_upgrade=True),
    ),
    "uv.lock → python": (["uv.lock"], _lanes(python=True, uv_lock=True, windows_arm64=True, docker=True, nix=True, e2e_upgrade=True)),
    "ts package → frontend": (["apps/desktop/src/app.tsx"], _lanes(frontend=True)),
    "ui-tui → frontend": (["ui-tui/src/entry.ts"], _lanes(frontend=True)),
    # Lockfile bump shifts every TS package's tree, but not the Python suite.
    "root lockfile → frontend, not python": (["pnpm-lock.yaml"], _lanes(frontend=True, npm_lock=True, docker=True, nix=True)),
    # The workspace config (overrides, release-age policy) shifts the same trees.
    "workspace config → frontend, not python": (["pnpm-workspace.yaml"], _lanes(frontend=True, docker=True, nix=True)),
    "docs app lockfile → site + npm_lock, not frontend": (
        ["apps/docs/package-lock.json"],
        _lanes(site=True, npm_lock=True),
    ),
    # The docs app has its own lane (site → docs-site-checks.yml); it must not
    # select the whole-product TypeScript matrix merely because it lives under
    # apps/ — that lane builds desktop/TUI/web and cannot fail on a docs change.
    "docs app source → site, not frontend": (
        ["apps/docs/src/components/CatalogFilters.tsx"],
        _lanes(site=True),
    ),
    # A docs app file the Python suite cannot read stays site-only.
    "docs app config → site": (["apps/docs/next.config.mjs"], _lanes(site=True)),
    # Both published model catalogs are pinned byte-for-byte by the Python
    # consumer contract, so either copy changing must run that suite.
    "legacy model catalog copy → python + site": (
        ["website/static/api/model-catalog.json"], _lanes(python=True, site=True),
    ),
    "canonical model catalog copy → python + site": (
        ["apps/docs/public/api/model-catalog.json"], _lanes(python=True, site=True),
    ),
    "other catalog feeds → site only": (
        ["apps/docs/public/api/plugins.json"], _lanes(site=True),
    ),
    "model catalog path lookalikes → site only": (
        ["apps/docs/public/api/model-catalog.json.map", "website/static/api/model-catalog.json.map"],
        _lanes(site=True),
    ),
    # uv lock --check re-resolves against PyPI, so it must stay off for any
    # diff that can't desync the lockfile — a registry blip on a docs PR
    # otherwise shows up as a blocking "uv.lock out of sync" red X.
    "docs → no uv_lock": (
        ["apps/docs/content/en/developer-guide/plugins/index.md"],
        _lanes(python=True, site=True),
    ),
    # Cross-language contract JSON under apps/: the pytest that pins it against
    # the Python side must run even when nothing else in the PR is Python.
    "generated gateway contract → python + frontend": (
        ["apps/shared/src/gateway-contract.generated.ts"],
        _lanes(python=True, frontend=True, e2e_desktop_core=True),
    ),
    "gateway OpenRPC document → python + frontend": (
        ["apps/shared/src/gateway-contract.openrpc.json"],
        _lanes(python=True, frontend=True, e2e_desktop_core=True),
    ),
    "control-socket vectors → python + frontend": (
        ["apps/shared/src/node/control-socket.vectors.json"],
        _lanes(python=True, frontend=True, e2e_desktop_core=True),
    ),
    "desktop slash-registry JSON → python + frontend": (
        ["apps/desktop/src/lib/desktop-slash-registry.json"],
        _lanes(python=True, frontend=True),
    ),
    "desktop card-tool names → python + frontend": (
        ["apps/desktop/src/lib/tool-render-class.ts"],
        _lanes(python=True, frontend=True),
    ),
    # The published CIMD document is asserted about by the Python suite, so a
    # lone edit there must not skip the lane that would catch a bad edit.
    "cimd document → python + site": (
        ["apps/docs/public/oauth/client-metadata.json"],
        _lanes(python=True, site=True),
    ),
    # tests/docs_site/ reads docs pages and the scripts that generate them.
    "docs page → python + site": (
        ["apps/docs/content/en/user-guide/bot-mode.md"],
        _lanes(python=True, site=True),
    ),
    "docs generator → python + site": (
        ["apps/docs/scripts/generate-skill-docs.py"],
        _lanes(python=True, scan=True, site=True),
    ),
    # SKILL.md reads like docs, but the skill-doc tests read skills/, so a
    # skill edit must still run Python.
    "skill md → python + site": (["skills/github/SKILL.md"], _lanes(python=True, site=True)),
    "dockerfile → docker meta": (["Dockerfile"], _lanes(docker_meta=True)),
    # The hadolint step runs it, so editing it alone must still run that step.
    "docker lint script → docker meta, no image build": (
        ["scripts/ci/lint_docker.sh"], _lanes(python=True, docker_meta=True, docker=False),
    ),
    # Only the flake reads these, so they run nix alone. No Python test opens
    # them, unlike pyproject.toml and uv.lock below.
    "nix module → nix only": (["nix/homeManagerModules.nix"], _lanes(nix=True)),
    "flake.nix → nix only": (["flake.nix"], _lanes(nix=True)),
    "flake.lock → nix only": (["flake.lock"], _lanes(nix=True)),
    # A flake-only file must not mask a Python change beside it.
    "nix + python → both": (["nix/checks.nix", "agent/x.py"], _lanes(python=True, scan=True, nix=True)),
    # install.ps1 and its PowerShell suites are exercised by platforms("windows")
    # pytest files, so they must turn on python (which gates tests-os). It picks
    # native ARM64 Python, which only the Windows ARM64 slices exercise.
    "install.ps1 → python + windows_arm64 + e2e_upgrade": (["scripts/install.ps1"], _lanes(python=True, windows_arm64=True, e2e_upgrade=True)),
    "installer suite → python + windows_arm64": (["scripts/tests/test-install-ps1-longpath.ps1"], _lanes(python=True, windows_arm64=True)),
    "installer pytest → windows_arm64": (
        ["tests/scripts/install/test_install_ps1_managed_python_provenance.py"],
        _lanes(python=True, python_prod=False, scan=True, windows_arm64=True),
    ),
    # The Windows desktop-update hand-off is a PowerShell integration surface:
    # its tests spawn the real script and poll its loopback server. They run
    # when the script, the Electron side that launches it, or their own test
    # files change — not on every hermes_state.py PR. The script runs a real
    # `hermes update`, and the Windows crash cells that kill it mid-run live in
    # the install + update journey, so it starts e2e_upgrade as well.
    "windows.ps1 → desktop_updater": (
        ["scripts/desktop-update/windows.ps1"],
        _lanes(python=True, desktop_updater=True, windows_arm64=True, e2e_upgrade=True, e2e_desktop_update=True),
    ),
    # The shipped updater page is exercised by the desktop Electron suite;
    # a page-only change must run that suite as well as the server tests.
    "updater ui.html → frontend + desktop_updater": (
        ["scripts/desktop-update/ui.html"],
        _lanes(python=True, frontend=True, desktop_updater=True, windows_arm64=True, e2e_upgrade=True, e2e_desktop_update=True),
    ),
    # tests-js/desktop-build-cache-inputs.test.mjs checks the key owner against the Node graph.
    "desktop cache key owner → python + frontend": (
        ["scripts/ci/desktop_build_cache.py"], _lanes(python=True, frontend=True, scan=True),
    ),
    "desktop-update test → desktop_updater": (
        ["tests/scripts/desktop_update/test_desktop_update_windows_progress.py"],
        _lanes(python=True, python_prod=False, scan=True, desktop_updater=True),
    ),
    "updater-process.ts → desktop_updater": (
        ["apps/desktop/electron/updater-process.ts"],
        _lanes(frontend=True, desktop_updater=True, e2e_desktop_update=True),
    ),
    # `.rs` lives under apps/, so it matches `frontend` too. That lane builds
    # TypeScript and cannot notice a Rust error — before `rust` existed it was
    # the ONLY lane a Rust change ran, and the crate's tests never executed.
    "rust source → rust": (
        ["apps/bootstrap-installer/src-tauri/src/powershell.rs"],
        _lanes(frontend=True, bootstrap=True, rust=True),
    ),
    "cargo lockfile → rust": (
        ["apps/bootstrap-installer/src-tauri/Cargo.lock"],
        _lanes(frontend=True, bootstrap=True, rust=True),
    ),
    # Non-.rs files in the crate still change what cargo builds.
    "tauri config → rust": (
        ["apps/bootstrap-installer/src-tauri/tauri.conf.json"],
        _lanes(frontend=True, bootstrap=True, rust=True),
    ),
    "ts source alone → no rust lane": (
        ["apps/bootstrap-installer/src/main.tsx"],
        _lanes(frontend=True, bootstrap=True),
    ),
    # Unknown top-level file keeps Python on rather than risk a silent skip.
    "unknown toplevel → python": (["Makefile"], _lanes(python=True)),
    "mixed docs+python → python": (["README.md", "agent/x.py"], _lanes(python=True, scan=True)),
    "mixed docs+frontend → frontend": (["README.md", "apps/x.tsx"], _lanes(frontend=True)),
    # tests-only diffs: pytest lanes stay ON, product jobs (Desktop E2E,
    # Docker) gate on python_prod and skip.
    "tests-only → python without python_prod": (
        ["tests/agent/test_foo.py"],
        _lanes(python=True, python_prod=False, scan=True),
    ),
    # conftest.py owns the _OS_MARKS skip logic, so it re-arms the
    # desktop_updater integration tests too (fail-open).
    # The shared harness can break every Python E2E suite.
    "conftest → python + desktop_updater + python e2e": (
        ["tests/conftest.py"],
        _lanes(python=True, python_prod=False, scan=True, desktop_updater=True, e2e=True, e2e_upgrade=True),
    ),
    "conftest fixture module → python + desktop_updater + python e2e": (
        ["tests/_fixtures/platform_gating.py"],
        _lanes(python=True, python_prod=False, scan=True, desktop_updater=True, e2e=True, e2e_upgrade=True),
    ),
    "tests + prod source → both lanes": (
        ["tests/agent/test_foo.py", "agent/x.py"],
        _lanes(python=True, scan=True),
    ),
    # Runner infrastructure is NOT tests-only — a bad runner edit can mask
    # real failures, so it keeps the conservative full lane set. The .py
    # runner additionally trips the supply-chain scan lane (executable
    # .py/.pth payloads are what it scans for).
    "test runner script → python_prod stays on": (
        ["scripts/run_tests_parallel.py"],
        _lanes(python=True, scan=True, e2e=True, e2e_upgrade=True),
    ),
    "runner launch module → same lanes as the runner": (
        ["scripts/run_tests_launch.py"],
        _lanes(python=True, scan=True, e2e=True, e2e_upgrade=True),
    ),
    "fork-server child → same lanes as the runner": (
        ["scripts/run_tests_fork_child.py"],
        _lanes(python=True, scan=True, e2e=True, e2e_upgrade=True),
    ),
    "bytecode precompile step → same lanes as the runner": (
        ["scripts/run_tests/precompile.py"],
        _lanes(python=True, scan=True, e2e=True, e2e_upgrade=True),
    ),
    # Supply-chain lanes
    ".pth file → scan": (["evil.pth"], _lanes(python=True, scan=True)),
    "setup.py → scan": (["setup.py"], _lanes(python=True, scan=True, docker=True, nix=True, e2e_upgrade=True)),
    "shared oxlint config → frontend": (
        ["oxlint.config.shared.mts"],
        _lanes(frontend=True),
    ),
    "oxlint diff-warning wrapper → python + frontend": (
        ["scripts/ci/oxlint-check.mjs"],
        _lanes(python=True, frontend=True),
    ),
    "web oxlint config → frontend": (
        ["web/oxlint.config.ts"],
        _lanes(frontend=True),
    ),
    # The bootstrap installer lane: shell installer, dev-checkout wrapper,
    # and the Tauri app's non-Rust sources.
    "install.sh → bootstrap lane": (
        ["scripts/install.sh"],
        _lanes(python=True, bootstrap=True, python_prod=True, e2e_upgrade=True, e2e_desktop_update=True),
    ),
    "setup-hermes.sh → bootstrap lane": (
        ["setup-hermes.sh"],
        _lanes(python=True, bootstrap=True, python_prod=True, e2e_upgrade=True),
    ),
    # Slow lanes on a pull request: an ordinary product change starts none of
    # them; the suite, its harness, or the code it guards starts its own.
    # Real SSH/Docker backend lane: the backends, the terminal tool, the real tests
    # and their sshd harness start it; neighbouring tools code does not.
    "ssh backend → remote_backends": (
        ["terminal_backends/ssh.py"], _lanes(python=True, scan=True, remote_backends=True)),
    "docker backend → remote_backends": (
        ["terminal_backends/docker.py"], _lanes(python=True, scan=True, remote_backends=True)),
    "terminal tool sibling → remote_backends": (
        ["terminal_backends/backends.py"], _lanes(python=True, scan=True, remote_backends=True)),
    "real docker backend test → remote_backends": (
        ["tests/tools/test_docker_backend_real.py"],
        _lanes(python=True, python_prod=False, scan=True, remote_backends=True)),
    "mocked docker unit test → no remote_backends": (
        ["tests/terminal_backends/test_docker_environment.py"], _lanes(python=True, python_prod=False, scan=True)),
    "sshd harness → remote_backends": (
        ["scripts/ci/start_test_sshd.sh"], _lanes(python=True, remote_backends=True)),
    "sshd container setup → remote_backends": (
        ["scripts/ci/test_sshd_container_setup.sh"], _lanes(python=True, remote_backends=True)),
    "other tool → no remote_backends": (["tools/builtin/files/tool.py"], _lanes(python=True, scan=True)),
    "gateway python → no slow lane": (["gateway/run.py", "agent/x.py"], _lanes(python=True, scan=True)),
    "desktop renderer → no slow lane": (["apps/desktop/src/app/chat/composer.tsx"], _lanes(frontend=True)),
    "python e2e suite → e2e only": (
        ["tests/e2e/core/sqlite/test_torture.py"],
        _lanes(python=True, python_prod=False, scan=True, e2e=True),
    ),
    "state db → e2e": (["persistence/sqlite/_state/wal.py"], _lanes(python=True, scan=True, e2e=True)),
    "upgrade suite → e2e_upgrade, not e2e": (
        ["tests/e2e/core/upgrade/pm/test_pm_lifecycle.py"],
        _lanes(python=True, python_prod=False, scan=True, e2e_upgrade=True),
    ),
    "updater → e2e_upgrade + desktop update": (
        ["hermes_cli/update_cmd_git.py"],
        _lanes(python=True, scan=True, e2e_upgrade=True, e2e_desktop_update=True),
    ),
    "PM → e2e_upgrade + docker": (["pm/environments.py"], _lanes(python=True, scan=True, windows_arm64=True, e2e_upgrade=True, docker=True)),
    "hermes_platform → windows_arm64": (["hermes_platform/host/facts.py"], _lanes(python=True, scan=True, windows_arm64=True, e2e_upgrade=True, e2e_desktop_update=True)),
    "setup-hermes.ps1 → windows_arm64": (["setup-hermes.ps1"], _lanes(python=True, windows_arm64=True)),
    "main_desktop.py → windows_arm64": (["hermes_cli/main_desktop.py"], _lanes(python=True, scan=True, desktop_updater=True, windows_arm64=True, e2e_upgrade=True, e2e_desktop_update=True)),
    "windows_ssh_runtime.py → windows_arm64": (["hermes_cli/windows_ssh_runtime.py"], _lanes(python=True, scan=True, windows_arm64=True)),
    "windows build deps → windows_arm64": (["scripts/windows-build-deps.ps1"], _lanes(python=True, windows_arm64=True)),
    "windows deps entrypoint → windows_arm64": (["scripts/build/windows-deps.ps1"], _lanes(python=True, windows_arm64=True, e2e_upgrade=True, e2e_desktop_update=True, docker=True)),
    # The update pipeline lives beyond the update_* family too: the entry
    # point, launch-time recovery, the gateway restart/pause surface.
    # main.py is also `hermes desktop --build-only`, the update's Desktop rebuild.
    "cmd_update entry → both update suites": (
        ["hermes_cli/main.py"], _lanes(python=True, scan=True, e2e_upgrade=True, e2e_desktop_update=True),
    ),
    "gateway status stamp → e2e_upgrade": (["gateway/status.py"], _lanes(python=True, scan=True, e2e_upgrade=True)),
    "desktop verify → desktop_updater + both update suites": (
        ["hermes_cli/desktop_update_verify.py"],
        _lanes(python=True, scan=True, desktop_updater=True, e2e_upgrade=True, e2e_desktop_update=True),
    ),
    "electron main → desktop update": (
        ["apps/desktop/electron/main.ts"],
        _lanes(frontend=True, e2e_desktop_update=True),
    ),
    "handoff result reader → desktop_updater + desktop update": (
        ["apps/desktop/electron/handoff-result.ts"],
        _lanes(frontend=True, desktop_updater=True, e2e_desktop_update=True),
    ),
    "desktop backend spawn → desktop core": (
        ["apps/desktop/electron/backend-child.ts"],
        _lanes(frontend=True, e2e_desktop_core=True),
    ),
    "desktop session resume → desktop core": (
        ["apps/desktop/src/app/session/hooks/use-session-actions/index.ts"],
        _lanes(frontend=True, e2e_desktop_core=True),
    ),
    "desktop core spec → desktop core": (
        ["apps/desktop/e2e/core/transcript-integrity.spec.ts"],
        _lanes(frontend=True, e2e_desktop_core=True),
    ),
    "desktop queue panel (lost-turn card) → desktop core": (
        ["apps/desktop/src/app/chat/composer/queue-panel.tsx"],
        _lanes(frontend=True, e2e_desktop_core=True),
    ),
    "desktop chat switch composer → desktop core": (
        ["apps/desktop/src/app/chat/composer/index.tsx"],
        _lanes(frontend=True, e2e_desktop_core=True),
    ),
    "desktop chat switch status → desktop core": (
        ["apps/desktop/src/app/chat/connection-status.ts"],
        _lanes(frontend=True, e2e_desktop_core=True),
    ),
    "desktop chat switch delay → desktop core": (
        ["apps/desktop/src/components/assistant-ui/thread/use-delayed-loading.ts"],
        _lanes(frontend=True, e2e_desktop_core=True),
    ),
    "desktop profile rail → desktop core": (
        ["apps/desktop/src/app/chat/sidebar/profile-switcher.tsx"],
        _lanes(frontend=True, e2e_desktop_core=True),
    ),
    "desktop update spec → desktop update, not core": (
        ["apps/desktop/e2e/update/app-update.spec.ts"],
        _lanes(frontend=True, e2e_desktop_update=True),
    ),
    # The update suite runs on the core suite's harness.
    "desktop core harness → both desktop suites": (
        ["apps/desktop/e2e/core/harness.ts"],
        _lanes(frontend=True, e2e_desktop_core=True, e2e_desktop_update=True),
    ),
    "image tests → docker": (
        ["tests/docker/test_image_smoke.py"],
        _lanes(python=True, python_prod=False, scan=True, docker=True),
    ),
    # Catalog entry data runs the catalog tests and the admission checks INSTEAD of the Python suite.
    "catalog entry → catalog only": (["plugin-catalog/foo.yaml"], _lanes(catalog=True, plugin_catalog=True, agent_catalog=True)),
    "plugin catalog removed.yaml → agent catalog too": (
        ["plugin-catalog/removed.yaml"],
        _lanes(catalog=True, plugin_catalog=True, agent_catalog=True),
    ),
    "catalog entry + email map → catalog only": (
        ["plugin-catalog/foo.yaml", "contributors/emails/a@example.com"],
        _lanes(catalog=True, plugin_catalog=True, agent_catalog=True),
    ),
    # An email map is not a catalog file: its tests run, the admission checks do not.
    "email map alone → catalog tests, no admission checks": (
        ["contributors/emails/a@example.com"], _lanes(catalog=True)),
    # The rules README is mirrored by a docs-page test, so it keeps the suite.
    "catalog README → python": (["plugin-catalog/README.md"], _lanes(python=True, plugin_catalog=True, agent_catalog=True)),
    "agent catalog entry → catalog only": (["agent-catalog/foo.yaml"], _lanes(catalog=True, agent_catalog=True)),
    "agent catalog README → python": (["agent-catalog/README.md"], _lanes(python=True, agent_catalog=True)),
    "bundled agent text → catalog only": (
        ["agent-catalog/bundled/foo/SOUL.md"], _lanes(catalog=True, agent_catalog=True)),
    # An official agent's package can ship scripts; those get the full suite.
    "bundled agent script → python": (
        ["agent-catalog/bundled/foo/skills/bar/scripts/run.py"], _lanes(python=True, scan=True, agent_catalog=True)),
    # Its code examples are held to the plugin API by a Python test.
    "plugins AGENTS.md → python": (["plugins/AGENTS.md"], _lanes(python=True)),
    # Any code next to the entry brings the full suite back.
    "catalog entry + code → python and catalog": (
        ["plugin-catalog/foo.yaml", "agent/display.py"],
        _lanes(python=True, scan=True, catalog=True, plugin_catalog=True, agent_catalog=True),
    ),
    # Fail open: CI-config / empty / blank diffs run everything.
    ".github change → all": ([".github/workflows/tests.yml"], DEFAULT),
    "action change → all": ([".github/actions/detect-changes/action.yml"], DEFAULT),
    # Workflows call just recipes, so the recipes are CI config too.
    "justfile change → all": (["justfile"], DEFAULT),
    "recipe python wrapper → all": (["scripts/hermes-python"], DEFAULT),
    "empty diff → all": ([], DEFAULT),
    "blank lines → all": (["", "  "], DEFAULT),
}


@pytest.mark.parametrize("files,expected", CASES.values(), ids=CASES.keys())
def test_classify(files, expected):
    assert classify(files) == expected


@pytest.mark.parametrize("files", [["README.md"], ["gateway/run.py"], ["apps/desktop/src/app.tsx"]])
def test_run_e2e_label_turns_every_slow_lane_on_and_nothing_else(files):
    labelled = classify(files, run_e2e=True)
    assert {lane for lane in SLOW_LANES if labelled[lane]} == SLOW_LANES
    unlabelled = classify(files)
    assert {k: v for k, v in labelled.items() if k not in SLOW_LANES} == \
        {k: v for k, v in unlabelled.items() if k not in SLOW_LANES}


def test_every_slow_lane_path_matches_a_tracked_file():
    """A renamed file silently stops starting its lane on pull requests.

    Every prefix in the slow-lane tables must still match something in the
    tree, or the lane only ever runs on main. A package init listed above a routed
    module counts when its directory does: it may be a namespace directory.
    """
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=_REPO, capture_output=True, text=True, check=False,
    )
    if tracked.returncode != 0:
        pytest.skip("not a git checkout")
    files = [_mod.original_path(f) for f in tracked.stdout.splitlines()]
    tables = {**_mod._E2E_LANES, "docker": _mod._DOCKER_PATHS, "nix": _mod._NIX_LANE_PATHS,
              "remote_backends": _mod._REMOTE_BACKEND_PATHS,
              "windows_arm64": _mod._WINDOWS_ARM64_PATHS}
    dead = {
        (lane, prefix)
        for lane, prefixes in tables.items()
        for prefix in prefixes
        if not any(f.startswith(prefix.removesuffix("__init__.py")) for f in files)
    }
    assert dead == set()


# Every file the `hermes update` pipeline runs on the update path (the step
# tables of the updater audit's cli-update and desktop-update code maps). A
# PR that edits only one of these must start the real-update suite that would
# catch the regression; before, main.py / _early_recovery.py / relaunch.py /
# gateway/ / hermes_bootstrap.py skipped both the Linux and Windows journeys.
_UPDATE_PATH_FILES = (
    "hermes_cli/main.py",
    "hermes_cli/main_dashboard.py",
    "hermes_cli/main_desktop.py",
    "hermes_cli/_early_recovery.py",
    "hermes_cli/venv_sync.py",
    "hermes_cli/update_lock.py",
    "hermes_cli/update_cmd.py",
    "hermes_cli/update_completion.py",
    "hermes_cli/update_cmd_windows.py",
    "hermes_cli/update_cmd_zip.py",
    "hermes_cli/_update_takeover.py",
    "hermes_cli/source_completion.py",
    "hermes_cli/source_build.py",
    "hermes_cli/source_releases.py",
    "hermes_cli/_launchers.py",
    "hermes_cli/gitlock.py",
    "hermes_cli/process_identity.py",
    "hermes_cli/relaunch.py",
    "hermes_cli/gateway.py",
    "hermes_cli/gateway_windows.py",
    "hermes_cli/gateway_migrate.py",
    "hermes_cli/desktop_update_verify.py",
    "hermes_bootstrap.py",
    "hermes_constants.py",
    "gateway/status.py",
    "gateway/control_socket.py",
    "gateway/code_skew.py",
    "scripts/desktop-update/windows.ps1",
    "scripts/desktop-update/posix.sh",
)
_DESKTOP_UPDATE_PATH_FILES = (
    "apps/desktop/electron/main.ts",
    "apps/desktop/electron/update-marker.ts",
    "apps/desktop/electron/update-gate.ts",
    "apps/desktop/electron/updater-process.ts",
    "apps/desktop/electron/updater/checkout.ts",
    "apps/desktop/electron/handoff-result.ts",
    "apps/desktop/electron/desktop-installation.ts",
    "apps/desktop/electron/backend-discovery.ts",
    "apps/desktop/electron/local-gateway.ts",
    "scripts/desktop-update/windows.ps1",
    "scripts/desktop-update/posix.sh",
    "hermes_cli/desktop_update_verify.py",
    "hermes_cli/main_desktop.py",
)


@pytest.mark.parametrize("path", _UPDATE_PATH_FILES)
def test_every_update_path_file_starts_the_real_update_suite(path):
    assert (_REPO / _mod.current_path(path)).is_file(), f"{path} is gone: update the classifier and this table"
    assert classify([_mod.current_path(path)])["e2e_upgrade"], path


@pytest.mark.parametrize("path", _DESKTOP_UPDATE_PATH_FILES)
def test_every_desktop_update_path_file_starts_the_desktop_update_suite(path):
    assert (_REPO / _mod.current_path(path)).is_file(), f"{path} is gone: update the classifier and this table"
    assert classify([_mod.current_path(path)])["e2e_desktop_update"], path


_REPO = Path(__file__).resolve().parents[2]


def _yaml(rel: str) -> dict:
    yaml = pytest.importorskip("hermes_yaml")
    return yaml.safe_load((_REPO / rel).read_text(encoding="utf-8-sig"))


def test_every_lane_reaches_the_composite_action():
    """The action is the one surface every consumer reads, so it must carry all
    of them — ci.yaml, nix.yml and docker.yml each re-export a different subset.
    """
    lanes = set(classify(["run_agent.py"]))
    action_outputs = set(_yaml(".github/actions/detect-changes/action.yml")["outputs"])
    assert lanes - action_outputs == set(), "lane(s) missing from the composite action's outputs"


def test_classifier_runs_in_the_detect_jobs_sparse_checkout(tmp_path):
    """The detect job checks out only its sparse list; an import outside it fails CI on every PR."""
    steps = _yaml(".github/workflows/ci.yaml")["jobs"]["detect"]["steps"]
    sparse = next(s["with"]["sparse-checkout"] for s in steps if "sparse-checkout" in s.get("with", {}))
    for rel in sparse.split():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        if (_REPO / rel).is_dir():
            shutil.copytree(_REPO / rel, tmp_path / rel, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(_REPO / rel, tmp_path / rel)
    # -I -S: only the sparse tree, never the repo or an installed copy, as on the runner.
    run = subprocess.run([sys.executable, "-I", "-S", "scripts/ci/classify_changes.py"], cwd=tmp_path,
                         input="gateway/__init__.py\n", capture_output=True, text=True, timeout=60, check=False)
    assert run.returncode == 0, run.stderr
    assert "python=true" in run.stdout.splitlines()
    assert "e2e_upgrade=true" in run.stdout.splitlines()

    pr_env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_OUTPUT", "GITHUB_EVENT_PATH", "GITHUB_STEP_SUMMARY")}
    pr_env["EVENT_NAME"] = "pull_request"
    pr_run = subprocess.run(
        [sys.executable, "-I", "-S", "scripts/ci/classify_changes.py"],
        cwd=tmp_path,
        env=pr_env,
        input="apps/desktop/e2e/core/boot-lifecycle.spec.ts\t\tmodified\n",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert pr_run.returncode == 0, pr_run.stderr
    pr_lines = pr_run.stdout.splitlines()
    assert "desktop_core_deflake=true" in pr_lines
    assert 'desktop_core_deflake_specs=["apps/desktop/e2e/core/boot-lifecycle.spec.ts"]' in pr_lines


def test_ci_jobs_only_gate_on_detect_outputs_that_detect_actually_declares():
    """An ``if`` that reads an undeclared output resolves to the empty string.

    The lane then reports "skipping" on every PR, forever, and nothing goes red
    — there is no error for referencing an output a job never declared. That is
    exactly how the ``rust`` lane shipped dead: the classifier emitted it and
    the composite action re-exported it, but ci.yaml's ``detect`` job did not,
    so ``needs.detect.outputs.rust`` was never anything but "".
    """
    ci = _yaml(".github/workflows/ci.yaml")
    declared = set(ci["jobs"]["detect"]["outputs"])

    referenced: set[str] = set()
    for job in ci["jobs"].values():
        for expr in _iter_if_expressions(job):
            referenced.update(re.findall(r"needs\.detect\.outputs\.(\w+)", expr))

    assert referenced, "found no detect-gated jobs — the walk is broken, not the wiring"
    assert referenced - declared == set(), "job(s) gate on an output detect never declares"


def _iter_if_expressions(job: object):
    """Yield every ``if:`` string in a job, including inside its steps, plus
    every reusable-workflow ``with:`` value (an undeclared output passed as an
    input is the same silent "")."""
    if not isinstance(job, dict):
        return
    if isinstance(cond := job.get("if"), str):
        yield cond
    for value in (job.get("with") or {}).values():
        if isinstance(value, str):
            yield value
    for step in job.get("steps", []) or []:
        if isinstance(step, dict) and isinstance(cond := step.get("if"), str):
            yield cond


# (caller workflow, job, called workflow, lane input) for every real-update
# suite: each runs on a PR exactly when its lane fires and then gates the merge.
_REAL_UPDATE_LANES = (
    ("ci.yaml", "tests", "tests.yml", "e2e_upgrade"),
    ("ci.yaml", "tests-os", "tests-os.yml", "e2e_upgrade"),
    ("ci.yaml", "e2e-desktop-core", "e2e-desktop-core.yml", "desktop_core_deflake"),
    ("ci.yaml", "e2e-desktop-update", "e2e-desktop-update.yml", "e2e_desktop_update"),
    ("tests-os.yml", "install-update-e2e", "windows-install-update-e2e.yml", "e2e_upgrade"),
    # Not an update suite, but the same contract: the real SSH/Docker backend lane.
    ("ci.yaml", "remote-backends", "remote-backends.yml", "remote_backends"),
    # Catalog-only PRs skip the suite, so their catalog tests must gate the merge.
    ("ci.yaml", "catalog-tests", "catalog-tests.yml", "catalog"),
    # The admission checks for catalog entries: schema and pinned source.
    ("ci.yaml", "plugin-catalog-ci", "plugin-catalog-ci.yml", "plugin_catalog"),
    ("ci.yaml", "agent-catalog-ci", "agent-catalog-ci.yml", "agent_catalog"),
)


@pytest.mark.parametrize("caller,job,called,lane", _REAL_UPDATE_LANES)
def test_real_update_suites_gate_the_merge_when_their_lane_fires(caller, job, called, lane):
    """A real-update suite that runs but cannot fail the merge is decoration.

    Each one must reach ``all-checks-pass`` (directly, or through the
    reusable workflow that calls it), be gated on its lane, and never be
    ``continue-on-error``: a red shard has to block the PR it ran for.
    """
    ci = _yaml(".github/workflows/ci.yaml")
    caller_jobs = _yaml(f".github/workflows/{caller}")["jobs"]
    assert caller_jobs[job]["uses"] == f"./.github/workflows/{called}"
    gate = caller_jobs[job].get("if", "") + json.dumps(caller_jobs[job].get("with") or {})
    assert lane in gate, f"{caller}::{job} is not gated on {lane}"
    root = job if caller == "ci.yaml" else "tests-os"
    assert root in ci["jobs"]["all-checks-pass"]["needs"]
    for name, body in _yaml(f".github/workflows/{called}")["jobs"].items():
        assert not body.get("continue-on-error"), f"{called}::{name} cannot fail the merge"


def test_remote_backends_lane_runs_test_files_that_exist_and_start_it():
    """The lane's test list and its path gate must agree: a renamed test file would
    otherwise drop silently out of the run (run_tests.sh skips a missing path) or stop
    starting the lane on the PR that edits it."""
    text = (_REPO / ".github/workflows/remote-backends.yml").read_text(encoding="utf-8-sig")
    paths = sorted(set(re.findall(r"(tests/[\w/.-]+\.py)", text)))
    assert paths
    assert [p for p in paths if not (_REPO / p).is_file()] == []
    assert [p for p in paths if not classify([p])["remote_backends"]] == []
    # A skip there is a missing host, not a pass; the runner, not a grep over its
    # progress line, decides that.
    assert "scripts/run_tests.sh --fail-on-skip" in text


def test_windows_venv_e2e_runs_only_test_files_that_exist():
    """``run_tests.sh`` drops a missing path (or a ``::node`` selector) without
    a word, so a stale entry silently stops running on every wine2e push."""
    text = (_REPO / ".github/workflows/windows-venv-e2e.yml").read_text(encoding="utf-8-sig")
    paths = re.findall(r"(tests/[\w/.:-]+)", text)
    assert paths
    assert [p for p in paths if "::" in p or not (_REPO / p).is_file()] == []


def _write_event(tmp_path, number: int | None = 88442) -> Path:
    payload = {"pull_request": {"number": number}} if number is not None else {}
    path = tmp_path / "event.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_pull_request_changed_files_skips_non_pr_events(monkeypatch):
    monkeypatch.setenv("EVENT_NAME", "push")
    monkeypatch.setenv("REPO", "NousResearch/hermes-agent")
    assert pull_request_changed_files() == []


def test_pull_request_changed_files_skips_without_pr_number(tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO", "NousResearch/hermes-agent")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(_write_event(tmp_path, number=None)))
    assert pull_request_changed_files() is None


def test_pull_request_changed_files_parses_gh_output(tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO", "NousResearch/hermes-agent")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(_write_event(tmp_path)))

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args[0],
            0,
            stdout=(
                "scripts/install.sh\ntests/scripts/install/test_install_sh_node_deps_workspaces.py\n"
                " apps/desktop/e2e/core/new.spec.ts\told\u2028name\trenamed\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(_mod.subprocess, "run", fake_run)
    assert pull_request_changed_files() == [
        "scripts/install.sh",
        "tests/scripts/install/test_install_sh_node_deps_workspaces.py",
        " apps/desktop/e2e/core/new.spec.ts\told\u2028name\trenamed",
    ]


def test_pull_request_changed_files_reports_failure_when_gh_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO", "NousResearch/hermes-agent")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(_write_event(tmp_path)))

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 1, stdout="", stderr="gh: Not Found")

    monkeypatch.setattr(_mod.subprocess, "run", fake_run)
    assert pull_request_changed_files() is None


def test_main_recovers_pr_files_instead_of_fail_open(monkeypatch, capsys):
    """A fork compare 404 must not turn every lane on for a CLI-only install."""
    monkeypatch.setattr(
        _mod,
        "pull_request_changed_files",
        lambda: ["scripts/install.sh", "tests/scripts/install/test_install_sh_node_deps_workspaces.py"],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)

    assert main() == 0
    out = capsys.readouterr().out
    assert "frontend=false" in out
    assert "python=true" in out
    assert "python_prod=true" in out


def test_main_still_fail_opens_when_recovery_is_empty(monkeypatch, capsys):
    monkeypatch.setattr(_mod, "pull_request_changed_files", list)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)

    assert main() == 0
    out = capsys.readouterr().out
    assert "frontend=true" in out


def test_main_reads_the_run_e2e_label(monkeypatch, capsys):
    monkeypatch.setattr(_mod, "pull_request_labels", lambda: [_mod.RUN_E2E_LABEL])
    monkeypatch.setattr(sys, "stdin", io.StringIO("gateway/run.py\n"))
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)

    assert main() == 0
    out = capsys.readouterr().out
    assert all(f"{lane}=true" in out for lane in SLOW_LANES)


def test_pull_request_labels_prefers_the_live_labels_over_the_replayed_event(tmp_path, monkeypatch):
    """A rerun replays the push's payload; a label added since must still count."""
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"number": 7, "labels": []}}), encoding="utf-8")
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO", "NousResearch/hermes-agent")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))

    live = subprocess.CompletedProcess([], 0, stdout="run-e2e\n", stderr="")
    monkeypatch.setattr(_mod.subprocess, "run", lambda *a, **k: live)
    assert pull_request_labels() == ["run-e2e"]

    failed = subprocess.CompletedProcess([], 1, stdout="", stderr="gh: Not Found")
    monkeypatch.setattr(_mod.subprocess, "run", lambda *a, **k: failed)
    event.write_text(json.dumps({"pull_request": {"number": 7, "labels": [{"name": "run-e2e"}]}}), encoding="utf-8")
    assert pull_request_labels() == ["run-e2e"]


def test_catalog_lane_runs_every_test_that_reads_the_shipped_catalog():
    """A catalog-only PR runs only the lane's discovered files, so a test that
    reads the real ``plugin-catalog/`` must be among them."""
    spec = importlib.util.spec_from_file_location("catalog_test_files", _REPO / "scripts/ci/catalog_test_files.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files = set(mod.catalog_test_files())
    for must in (
        "tests/hermes_cli/test_plugin_catalog.py",
        "tests/scripts/test_validate_plugin_catalog.py",
        "tests/hermes_cli/test_validate_agent_catalog.py",
        "tests/scripts/test_contributor_map.py",
        "tests/docs_site/test_extract_plugins.py",
    ):
        assert must in files
    assert not any(f.startswith("tests/e2e/") for f in files)
    text = (_REPO / ".github/workflows/catalog-tests.yml").read_text(encoding="utf-8-sig")
    assert "scripts/ci/catalog_test_files.py" in text and "scripts/run_tests.sh" in text


def test_a_rename_counts_under_its_old_path_too(monkeypatch, capsys):
    """Moving a file out of a slow lane's tree must still start that lane."""
    monkeypatch.setattr(_mod, "pull_request_labels", list)
    monkeypatch.setattr(sys, "stdin", io.StringIO("docs/moved.md\tDockerfile\n"))
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)

    assert main() == 0
    assert classify(["Dockerfile"])["docker"] and "docker=true" in capsys.readouterr().out


def test_a_list_at_the_compare_cap_runs_every_lane(monkeypatch, capsys):
    """The compare API stops at 300 files without saying so; a docs-only first page must not skip lanes."""
    monkeypatch.setattr(_mod, "pull_request_labels", list)
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(f"docs/page{i}.md\n" for i in range(300))))
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)

    assert main() == 0
    out = capsys.readouterr().out
    assert "python=true" in out and all(f"{lane}=true" in out for lane in SLOW_LANES)


def test_main_emits_deflake_outputs_and_preserves_lane_routing_for_status_tsv(
    tmp_path, monkeypatch, capsys,
):
    stdin_lines = "\n".join([
        "apps/desktop/e2e/core/no-idle-reap.spec.ts\t\tmodified",
        "apps/desktop/e2e/core/boot-lifecycle.spec.ts\t\tadded",
        "apps/desktop/e2e/core/line\u2028separator.spec.ts\t\tmodified",
        "apps/desktop/e2e/core/deleted.spec.ts\t\tremoved",
        "apps/desktop/e2e/core/process-census.unit.test.ts\t\tmodified",
        "docs/moved.md\tDockerfile\trenamed",
    ]) + "\n"
    gh_output = tmp_path / "github_output.txt"
    gh_summary = tmp_path / "step_summary.md"
    monkeypatch.setattr(_mod, "pull_request_labels", list)
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(gh_summary))
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin_lines))

    assert main() == 0
    capsys.readouterr()
    outputs = dict(line.split("=", 1) for line in gh_output.read_text(encoding="utf-8").splitlines())
    assert outputs["desktop_core_deflake"] == "true"
    assert json.loads(outputs["desktop_core_deflake_specs"]) == [
        "apps/desktop/e2e/core/boot-lifecycle.spec.ts",
        "apps/desktop/e2e/core/line\u2028separator.spec.ts",
        "apps/desktop/e2e/core/no-idle-reap.spec.ts",
    ]
    # Status words ("added", "removed", "renamed") must never leak into lane paths as unknown files.
    assert outputs["python"] == "false"
    assert outputs["frontend"] == "true"
    assert outputs["docker"] == "true"
    assert outputs["e2e_desktop_core"] == "true"
    assert "boot-lifecycle.spec.ts" in gh_summary.read_text(encoding="utf-8")

    # On push, the same input produces empty deflake outputs.
    gh_output_push = tmp_path / "github_output_push.txt"
    monkeypatch.setenv("EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_OUTPUT", str(gh_output_push))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin_lines))
    assert main() == 0
    capsys.readouterr()
    push_outputs = dict(
        line.split("=", 1) for line in gh_output_push.read_text(encoding="utf-8").splitlines()
    )
    assert push_outputs["desktop_core_deflake"] == "false"
    assert push_outputs["desktop_core_deflake_specs"] == ""


def test_every_core_file_defining_an_sdk_export_runs_the_docs_lane():
    """generate-sdk-docs.py renders these files; griffe, which it needs, is only in the docs lane."""
    root = _PATH.parents[2]
    api = json.loads((root / "hermes_cli/data/plugin_api.json").read_text(encoding="utf-8"))
    modules = {e for g in api["groups"] for e in g["entries"] if e.split(".")[0] == "hermes_sdk"}
    sources = set()
    for module in map(importlib.import_module, modules):
        for export in (getattr(module, name) for name in module.__all__):
            for owner in inspect.getmro(export) if inspect.isclass(export) else [export]:
                path = getattr(sys.modules.get(getattr(owner, "__module__", None) or ""), "__file__", None)
                if path and Path(path).is_relative_to(root):
                    sources.add(Path(path).relative_to(root).as_posix())
    assert "hermes_cli/plugin_events.py" in sources
    assert not {path for path in sources if not classify([path])["site"]}
    assert all((root / _mod.current_path(path)).is_file() for path in _mod._SDK_DOC_SOURCES)


@pytest.mark.platforms("posix")
def test_pull_request_files_come_from_the_checkout_when_the_api_refuses(tmp_path, monkeypatch):
    """GitHub's hourly API quota is shared by every run in the repo; spent, it failed CI on every PR."""
    def git(where, *args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=where, check=True,
                              capture_output=True, text=True).stdout.strip()

    origin = tmp_path / "origin"
    (origin / "docs").mkdir(parents=True)
    git(origin, "init", "-q", "-b", "main")
    git(origin, "config", "uploadpack.allowFilter", "true")
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    for name in ("old name.py", "docs/gone.md", "kept.py"):
        (origin / name).write_text(name)
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "base")
    git(origin, "checkout", "-qb", "pr")
    git(origin, "mv", "old name.py", "new name.py")
    git(origin, "rm", "-q", "docs/gone.md")
    git(origin, "commit", "-qm", "pr")
    head = git(origin, "rev-parse", "HEAD")
    git(origin, "checkout", "-q", "main")
    (origin / "kept.py").write_text("main moved on")
    git(origin, "commit", "-qam", "main moved on")
    git(origin, "merge", "-q", "--no-ff", "--no-edit", "pr")
    git(tmp_path, "clone", "-q", "--depth=1", "--filter=blob:none", origin.as_uri(), "checkout")

    monkeypatch.chdir(tmp_path / "checkout")
    monkeypatch.setattr(_mod, "_gh_lines", lambda *args: None)
    monkeypatch.setattr(_mod, "_pull_request_number", lambda: "42")
    for key, value in {"EVENT_NAME": "pull_request", "REPO": "owner/repo", "HEAD_SHA": head}.items():
        monkeypatch.setenv(key, value)

    files = {(entry.path, entry.status) for entry in _mod.parse_changed_files(_mod.pull_request_changed_files() or [])}
    assert files == {("old name.py", "removed"), ("new name.py", "added"), ("docs/gone.md", "removed")}

    # A checkout of anything but this pull request's merge is no answer.
    monkeypatch.setenv("HEAD_SHA", "0" * 40)
    assert _mod.pull_request_changed_files() is None
