#!/usr/bin/env bash
# Canonical test runner for hermes-agent. Run this instead of calling
# `pytest` directly to guarantee your local run matches CI behavior.
#
# What this script enforces:
#   * Per-file isolation via scripts/run_tests_parallel.py — each test
#     file runs in its own freshly-spawned `python -m pytest <file>`
#     subprocess. No xdist, no shared workers, no module-level leakage
#     between files.
#   * TZ=UTC, LANG=C.UTF-8, PYTHONHASHSEED=0 (deterministic)
#   * Env vars blanked (conftest.py also does this, but this
#     is belt-and-suspenders for anyone running pytest outside our
#     conftest path — e.g. on a single file)
#   * The checkout's test environment (via scripts/run-in-hermes-env when needed)
#
# Usage:
#   scripts/run_tests.sh                            # full suite
#   scripts/run_tests.sh -j 4                       # cap parallelism
#   scripts/run_tests.sh tests/agent/               # discover only here
#   scripts/run_tests.sh tests/agent/ tests/acp_adapter/    # multiple roots
#   scripts/run_tests.sh tests/foo.py               # single file
#   scripts/run_tests.sh tests/foo.py -q            # path + bare pytest flag
#   scripts/run_tests.sh tests/foo.py -v --tb=long  # bare flags "just work"
#   scripts/run_tests.sh -k 'pattern'               # value flags pass through too
#   scripts/run_tests.sh tests/foo.py -- --tb=long  # explicit '--' still works
#
# Bare pytest flags (anything starting with '-' that isn't one of this
# runner's own options: -j/--jobs, --paths, --slice, --file-timeout, etc.)
# are forwarded to each per-file pytest invocation automatically — no '--'
# separator required. The explicit '--' form still works and stacks with
# bare flags. Positional path arguments override the default discovery
# root (tests/).

set -euo pipefail

# ── Refuse to operate on a live Hermes home ──────────────────────────────────
# A HERMES_HOME inherited from a gateway- or agent-launched shell points at the
# OPERATOR'S live home. The pytest children are sandboxed twice (tests/conftest.py
# redirects the home before any test-module import, and tests/home_io_guard.py
# blocks writes into the real root), but everything this runner does BEFORE and
# AROUND pytest — pm provisioning, scratch/env setup, helper scripts, log-based
# monitors tailing the home — resolves the inherited home directly. A fixture
# route logged by any of those lands in the live agent.log and pages whoever
# watches it. Production homes are therefore never honored here: unset and let
# the run get a faked home, loudly.
_runner_live_home() {
  local account h
  account="$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6)"
  # The operator's account home, not (necessarily) $HOME: the runner may fake
  # HOME itself, and a profile home (<root>/profiles/<name>) is live too.
  for h in "${HOME:-}/.hermes" "${account:+$account/.hermes}"; do
    [ -n "$h" ] && [ "$h" != "/.hermes" ] || continue
    case "${HERMES_HOME%/}" in
      "$h" | "$h"/*) printf '%s\n' "$h"; return 0 ;;
    esac
  done
  return 1
}
if [ -n "${HERMES_HOME:-}" ] && _runner_live_home >/dev/null; then
  echo "refusing HERMES_HOME=$HERMES_HOME: it resolves inside a live Hermes home ($(_runner_live_home))." >&2
  echo "Unsetting it for this run — pytest gets a faked home and nothing here can touch live state." >&2
  unset HERMES_HOME
fi

# ── Locate repo root ────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ── Locate python ───────────────────────────────────────────────────────────
# The suite runs under the checkout's isolated test environment (pm.testenv),
# and only there: unless the inherited environment is current for this
# checkout, this script re-executes itself under scripts/run-in-hermes-env,
# which syncs and applies it. That holds however the script is launched
# (`scripts/run_tests.sh`, `bash scripts/run_tests.sh`, from CI or a shell), so
# a branch switch or lock edit never runs the suite against the previous
# dependency set.
#
# Without an activation, an explicit HERMES_PYTHON that has pytest is honored:
# the Nix devShell's editable venv and CI's minimal installer lanes provide
# one on purpose. The import check matters: a wrapped `hermes` binary exports
# HERMES_PYTHON pointing at a release venv without pytest.
_has_pytest() { [ -n "$1" ] && [ -x "$1" ] && "$1" -c 'import pytest' 2>/dev/null; }
# shellcheck source=scripts/_activation.sh
. "$SCRIPT_DIR/_activation.sh"

# A test run under a faked HOME (worktree lanes, probe homes) provisions its
# test environment from the OS account's tool store instead of downloading
# ~1 GB of tools into every temporary home, but only while that store already
# records this checkout's pins (_store_has_pins). The check runs unlocked
# before `pm install` takes the store's install lock, so it keeps runs that
# START on different pins apart; it does not cover the window in between, where
# the account's own `hermes update` (or a run on other pins) can re-point
# facts.json and this run's `pm install` then re-stages its pins over them.
# Only this runner's own provisioning gets HERMES_RUNTIME_DIR: the pytest
# children below start from `env -i` without it, so tests that exercise setup,
# install or update resolve their own stores. Their PATH still holds the
# account store's tool dirs, so a test writing through a PATH tool
# (`pip install`, `npm -g`) would write into the account store. An explicit
# HERMES_RUNTIME_DIR, a custom HERMES_HOME, a home that already holds a store,
# or an account without a usable store keep today's per-home layout, unless
# what they name is the account's store (_avoid_account_stores).
# Prints the OS account's home when HOME is faked (it is not that home).
_account_home() {
  local account
  account="$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6)"
  [ -n "$account" ] || account="$(dscl . -read "/Users/$(id -un)" NFSHomeDirectory 2>/dev/null | sed -n 's/^NFSHomeDirectory: *//p')"
  [ -n "$account" ] && [ -d "$account" ] && [ ! "$account" -ef "$HOME" ] || return 1
  printf '%s\n' "$account"
}
# Prints the account home, then the pinned Python minor.
_account_tool_store() {
  local account py_minor
  [ -z "${HERMES_RUNTIME_DIR:-}" ] || return 1
  case "${HERMES_HOME:-}" in "" | "$HOME/.hermes" | "$HOME/.hermes/"*) ;; *) return 1 ;; esac
  [ ! -f "$HOME/.hermes/tools/facts.json" ] || return 1
  account="$(_account_home)" || return 1
  [ -f "$account/.hermes/tools/facts.json" ] && [ -w "$account/.hermes/tools" ] || return 1
  py_minor="$(_store_has_pins "$account/.hermes/tools")" || return 1
  printf '%s\n%s\n' "$account" "$py_minor"
}
# The pin rule covers a faked-HOME run that names the account's store itself.
# An explicit HERMES_RUNTIME_DIR (the recipe lanes used before this runner
# shared by itself) or an inherited HERMES_HOME (an agent's shell exports one)
# makes pm resolve that store with no check, and `pm install` then re-stages
# this checkout's pins over the ones the account's own Hermes runs on: its
# tools read as not installed and a running browser loses its directory.
# Such a run provisions the faked home's own store instead, and is refused when
# that store is a link into the account's, or when no interpreter can tell
# which store pm would pick: setup fetches its own Python and would provision
# whatever that turns out to be.
# Prints the account's stores: its default home's, and the one
# HERMES_DATA_DIR_SUFFIX selects (hermes_constants._platform_default_hermes_home).
_account_stores() {
  local account suffix
  account="$(_account_home)" || return 0
  for suffix in "" ${HERMES_DATA_DIR_SUFFIX:+"$HERMES_DATA_DIR_SUFFIX"}; do
    if [ -f "$account/.hermes$suffix/tools/facts.json" ]; then
      printf '%s\n' "$account/.hermes$suffix/tools"
    fi
  done
}
# Prints the store of the newline-separated STORES that PATH is, by identity.
_which_store() {
  local store
  while IFS= read -r store; do
    if [ "$1" -ef "$store" ]; then printf '%s\n' "$store"; return 0; fi
  done <<<"$2"
  return 1
}
# Prints PATH as pm's Path.resolve() reads it in the checkout, where setup reads
# it (setup-hermes.sh cd's there first): every symlink followed, dangling ones
# too, a `..` taken after the link it follows, a missing part kept as written.
# `-ef` alone stats the literal path, so `<store>/missing/..` would not match
# <store>. Status 1 past 40 links (the kernel's limit; Path.resolve() keeps
# going there, but refusing is the stricter choice) or when readlink fails.
_resolved_path() {
  local resolved="" rest="$1" part target hops=0
  case "$rest" in /*) ;; *) resolved="$(cd -P "$REPO_ROOT" && pwd)"; resolved="${resolved%/}" ;; esac
  while [ -n "$rest" ]; do
    part="${rest%%/*}"
    case "$rest" in */*) rest="${rest#*/}" ;; *) rest="" ;; esac
    case "$part" in
      "" | .) ;;
      ..) resolved="${resolved%/*}" ;;
      *) if [ -L "$resolved/$part" ]; then
           hops=$((hops + 1))
           [ "$hops" -le 40 ] || return 1
           # $(...) strips every trailing newline, and BSD readlink adds none
           # to a target already ending in one: read it bare, then strip x.
           target="$(readlink -n "$resolved/$part" && printf x)" || return 1
           target="${target%x}"
           case "$target" in /*) resolved="" ;; esac
           rest="$target${rest:+/$rest}"
         else
           resolved="$resolved/$part"
         fi ;;
    esac
  done
  printf '%s\n' "${resolved:-/}"
}
# Prints the store this run's `pm install` writes: HERMES_RUNTIME_DIR as pm
# takes it, else pm's own resolver (stamps, HERMES_HOME, profiles), run by the
# bootstrap interpreter found beside STORE; says why on stderr when it cannot.
_pm_store() (
  if [ -n "${HERMES_RUNTIME_DIR:-}" ]; then
    _resolved_path "$HERMES_RUNTIME_DIR" && exit
    echo "error: faked HOME: HERMES_RUNTIME_DIR cannot be resolved (more than 40 symlinks, or a link readlink cannot read)" >&2
    exit 1
  fi
  # Asked and resolved from the checkout, as setup asks: a relative HERMES_HOME
  # names a store there, not in the caller's directory.
  cd "$REPO_ROOT" || exit 1
  if ! python="$(HERMES_RUNTIME_DIR="$1" hermes_bootstrap_python "$REPO_ROOT")"; then
    echo "error: faked HOME: no bootstrap Python to ask pm which tool store this run provisions" >&2
    exit 1
  fi
  PYTHONHOME= "$python" -I -B -c 'import sys
sys.path.insert(0, sys.argv[1])
from pm.environments import store_root
try:
    print(store_root(sys.argv[1]).resolve())
except Exception as error:
    sys.exit(f"error: faked HOME: pm cannot resolve the tool store this run provisions: {error}")' "$REPO_ROOT"
)
# Points HERMES_RUNTIME_DIR away from an account store that this run's
# `pm install` would write other pins into; status 1 when it cannot.
_avoid_account_stores() {
  local stores target named fallback
  stores="$(_account_stores)"
  [ -n "$stores" ] || return 0
  # Both print one newline after the path; the x keeps a path's own from $(...).
  if ! target="$(_pm_store "${stores%%$'\n'*}" && printf x)"; then
    echo "error: faked HOME: cannot check whether that is the account's tool store (${stores//$'\n'/, }); set HERMES_RUNTIME_DIR to a store of this home's own" >&2
    return 1
  fi
  target="${target%$'\nx'}"
  # setup-hermes.sh stages its bootstrap uv into $HOME/.hermes/tools before pm
  # runs; when that is the account's store, point it at the one pm provisions.
  if [ -z "${HERMES_RUNTIME_DIR:-}" ] && _which_store "$HOME/.hermes/tools" "$stores" >/dev/null; then
    export HERMES_RUNTIME_DIR="$target"
  fi
  named="$(_which_store "$target" "$stores")" || return 0
  ! _store_has_pins "$named" >/dev/null || return 0
  # The suffix is appended literally (hermes_constants), `..` included.
  if ! fallback="$(_resolved_path "$HOME/.hermes${HERMES_DATA_DIR_SUFFIX:-}/tools" && printf x)"; then
    echo "error: faked HOME: $HOME/.hermes${HERMES_DATA_DIR_SUFFIX:-}/tools cannot be resolved (more than 40 symlinks, or a link readlink cannot read)" >&2
    return 1
  fi
  fallback="${fallback%$'\nx'}"
  if _which_store "$fallback" "$stores" >/dev/null; then
    echo "error: faked HOME: $fallback is the account's tool store $named, which records other pins; set HERMES_RUNTIME_DIR to a store of this home's own" >&2
    return 1
  fi
  export HERMES_RUNTIME_DIR="$fallback"
  echo "▶ faked HOME: the account's tool store records other pins; provisioning $HERMES_RUNTIME_DIR instead"
}
# Read-only check that the store already records this checkout's pins
# (scripts/tool_store_pins.py says why and what counts); prints the Python minor.
_store_has_pins() {
  local python
  python="$(HERMES_RUNTIME_DIR="$1" hermes_bootstrap_python "$REPO_ROOT")" || return 1
  PYTHONHOME= "$python" -I -B "$REPO_ROOT/scripts/tool_store_pins.py" "$REPO_ROOT" "$1" 2>/dev/null
}
# Picks the tool store the setup below provisions; status 1 refuses the run.
# Only a run that reaches setup asks: one that never provisions has no store
# to keep off the account's.
_choose_tool_store() {
  local shared account
  shared="$(_account_tool_store)" || { _avoid_account_stores; return; }
  account="${shared%%$'\n'*}"
  export HERMES_RUNTIME_DIR="$account/.hermes/tools"
  # setup-hermes.sh's uv-managed bootstrap interpreter is the same kind of
  # cache, but only reused: a missing pinned minor would download into it.
  if [ -z "${UV_PYTHON_INSTALL_DIR:-}" ] && [ -w "$account/.local/share/uv/python" ] \
      && compgen -G "$account/.local/share/uv/python/cpython-${shared#*$'\n'}[.-]*" >/dev/null; then
    export UV_PYTHON_INSTALL_DIR="$account/.local/share/uv/python"
  fi
  echo "▶ faked HOME: using the account's tool store $HERMES_RUNTIME_DIR"
}
if [ -z "${__HERMES_ACTIVATED:-}" ] && _has_pytest "${HERMES_PYTHON:-}"; then
  PYTHON="$HERMES_PYTHON"
  echo "▶ not activated — using HERMES_PYTHON: $PYTHON"
else
  if ! hermes_activation_current "$REPO_ROOT"; then
    if [ -n "${__HERMES_TESTS_REEXEC:-}" ]; then
      echo "error: run-in-hermes-env did not produce a current environment for $REPO_ROOT" >&2
      exit 1
    fi
    _choose_tool_store || exit 1
    echo "▶ environment missing or stale for $REPO_ROOT — re-running under run-in-hermes-env" >&2
    export __HERMES_TESTS_REEXEC=1
    exec "$SCRIPT_DIR/run-in-hermes-env" "$BASH" "${BASH_SOURCE[0]}" "$@"
  fi
  PYTHON="${__HERMES_TEST_PYTHON:-}"
  if ! _has_pytest "$PYTHON"; then
    echo "error: activation provided no test interpreter with pytest (__HERMES_TEST_PYTHON=${PYTHON:-unset})" >&2
    exit 1
  fi
fi


# ── Live-gateway plugin (computed before we drop env) ───────────────────────
EXTRA_PYTHONPATH=""
EXTRA_PYTEST_PLUGINS=""
if [ -f "$HOME/.hermes/pytest_live_guard.py" ]; then
  EXTRA_PYTHONPATH="$HOME/.hermes"
  EXTRA_PYTEST_PLUGINS="pytest_live_guard"
fi


# ── Windows location variables (computed before we drop env) ───────────────
# `env -i` forwards HOME, which is enough on POSIX. Native Windows CPython
# resolves Path.home() from USERPROFILE (or HOMEDRIVE+HOMEPATH), stdlib
# platform paths come from LOCALAPPDATA/APPDATA, ssl/sockets need SYSTEMROOT,
# and tempfile needs TEMP/TMP. Dropping them breaks collection on native
# Windows (issues #67385, #70813). PATHEXT is also required: without .EXE,
# PowerShell opens a native child as a document without waiting for its exit.
# PSModuleAnalysisCachePath: the hosted Windows images point PowerShell at a
# shared module analysis cache, which CI warms before the tests (tests-os.yml).
# Without it a test's powershell.exe child falls back to a cold per-user cache
# and re-analyses every installed module (~22s per launch on arm64 runners).
# Git for Windows' bash may expose these names uppercased (COMSPEC, PROGRAMFILES),
# so both spellings are listed; without ComSpec PowerShell's cmd.exe launches fail.
# windows-deps.ps1 (PM's ARM64 build tools) also resolves vcpkg under SYSTEMDRIVE.
# These are location variables, not
# credentials, so forwarding them keeps the isolation intent intact. Each is
# only forwarded when actually set, so POSIX runs are byte-for-byte unchanged.
WIN_ENV=()
for _win_var in USERPROFILE HOMEDRIVE HOMEPATH LOCALAPPDATA APPDATA SYSTEMROOT SYSTEMDRIVE TEMP TMP \
    ComSpec COMSPEC PATHEXT PROGRAMFILES ProgramFiles PROGRAMDATA ProgramData PSModuleAnalysisCachePath; do
  if [ -n "${!_win_var:-}" ]; then
    WIN_ENV+=("$_win_var=${!_win_var}")
  fi
done
# Native build toolchain (Windows arm64 has no wheels for every pinned C extension, so
# `uv sync` inside a PM test compiles ruamel-yaml-clib and friends). The MSVC developer
# environment is exported by scripts/build/windows-deps.ps1 into the job env; without
# INCLUDE/LIB/VSINSTALLDIR the build backend reports "Visual C++ 14.0 or greater is
# required". These describe compiler locations, not credentials.
for _tool_var in INCLUDE LIB LIBPATH VSINSTALLDIR VCINSTALLDIR VCToolsInstallDir VCToolsVersion \
    VCToolsRedistDir WindowsSdkDir WindowsSDKVersion WindowsSdkBinPath WindowsSdkVerBinPath \
    WindowsLibPath UCRTVersion UniversalCRTSdkDir VSCMD_ARG_HOST_ARCH VSCMD_ARG_TGT_ARCH VSCMD_VER \
    DevEnvDir ExtensionSdkDir Platform CARGO_HOME RUSTUP_HOME RUSTUP_TOOLCHAIN \
    CARGO_TARGET_AARCH64_PC_WINDOWS_MSVC_LINKER CC_aarch64_pc_windows_msvc CC CXX AR \
    VCPKG_ROOT OPENSSL_DIR OPENSSL_STATIC OPENSSL_LIB_DIR OPENSSL_INCLUDE_DIR; do
  if [ -n "${!_tool_var:-}" ]; then
    WIN_ENV+=("$_tool_var=${!_tool_var}")
  fi
done
# setuptools locates the compiler through vswhere under "%ProgramFiles(x86)%\Microsoft Visual
# Studio\Installer"; without that variable a primed INCLUDE/LIB still reads as "Visual C++ 14.0
# or greater is required". The parenthesised name cannot be read with ${!var}, and Git for
# Windows' bash may expose it uppercased (PROGRAMFILES(X86)), so match the name case-insensitively
# like Windows does. Without it windows-deps.ps1 cannot find vswhere and tries to install Visual
# Studio instead.
_pf86="$(awk 'BEGIN { for (name in ENVIRON) if (tolower(name) == "programfiles(x86)") { print ENVIRON[name]; exit } }')"
[ -z "$_pf86" ] || WIN_ENV+=("ProgramFiles(x86)=$_pf86")

# ── Test-runner knobs (computed before we drop env) ────────────────────────
# The runner's own documented environment knobs must survive the hermetic
# `env -i` below, or they are silent no-ops for anyone invoking this script:
#
#   * HERMES_TEST_WORKERS / PATHS / FILE_TIMEOUT / FILE_RETRIES / SLICE are
#     read by run_tests_parallel.py at argparse-default time — inside the
#     stripped environment.
#   * HERMES_TEST_IMAGE is read by tests/docker/conftest.py to skip its
#     session-scoped `docker build`. CI's docker.yml sets it to the image
#     the build step just loaded; stripping it made every per-file pytest
#     subprocess rebuild the 5GB image from a cold builder cache instead
#     (~4 min per worker per run, and the rebuilt image lacked the
#     HERMES_GIT_SHA build-arg the workflow bakes in).
#   * HERMES_E2E_REQUIRE_TUI turns a missing Ink TUI build into a failure in
#     tests/e2e/core/terminal instead of a skip (set by the e2e CI job).
#   * CI / GITHUB_ACTIONS tell suites they run on a disposable runner (e.g.
#     tests/e2e/core/upgrade runs the real updater unsandboxed only there).
#   * HERMES_E2E_WINDOWS_INSTALL opts tests/e2e/core/windows_update into running
#     the real install.ps1 (it writes HKCU PATH); HERMES_E2E_MACHINE_ROOT,
#     HERMES_E2E_PROFILES_ROOT and HERMES_E2E_ARTIFACTS place its fake machines,
#     their user profiles and the transcripts CI uploads.
#   * HERMES_E2E_STRICT_ACCEPTANCE makes tests/e2e/core/_pending_fixes.py's
#     known gaps hard failures in an acceptance run (workflow dispatch input).
#   * HERMES_E2E_UPGRADE_BASE (older name HERMES_E2E_N1_REF) picks the release
#     tests/e2e/core/upgrade starts from: a tag, a commit, or an updater
#     generation (by-path, handoff, pre-handoff); unset, the newest release.
#     HERMES_E2E_INSTALL_REF installs a patched commit in its place (proving a
#     leg red), HERMES_E2E_GIT_OBJECTS names an extra object store for its
#     smart-HTTP origin, HERMES_E2E_KEEP_ROOT keeps its sandbox roots.
#   * HERMES_TEST_SSH_HOST / _USER / _PORT / _KEY and HERMES_TEST_DOCKER_IMAGE
#     arm the real-backend tests (tests/terminal_backends/test_ssh_environment.py,
#     tests/tools/test_docker_backend_real.py); remote-backends.yml points them at
#     a throwaway sshd container and a small public image. The key is a
#     per-run throwaway, never a credential.
#   * HERMES_TEST_WORKER_SLOT is set by run_tests_parallel.py in every pytest
#     process it starts; a runner nested inside one (a test of this script)
#     must see it to skip the machine-wide worker-slot pool, since its parent
#     file already holds a slot and waiting for another could deadlock.
#
# These are test-infrastructure knobs, not credentials — same class as the
# HERMES_RUN_SLOW_PET_TESTS / HERMES_E2E_BROWSER / HERMES_RUN_E2E opt-ins
# forwarded below.
# SSL_CERT_FILE/DIR are trust-store locations: the pinned interpreter's
# OpenSSL has no compiled-in bundle path on NixOS, so network tests (PM
# downloads, channel reads) need the host's pointer to verify TLS.
# Keep this an explicit allowlist (no HERMES_TEST_* glob) so the "no
# credential can leak" property stays auditable at a glance.
TEST_ENV=()
for _test_var in HERMES_TEST_IMAGE HERMES_TEST_WORKERS HERMES_TEST_PATHS \
  HERMES_TEST_FILE_TIMEOUT HERMES_TEST_FILE_RETRIES HERMES_TEST_SLICE HERMES_TEST_FORKSERVER \
  HERMES_TEST_POOLED HERMES_TEST_BATCH_SIZE HERMES_TEST_SHUFFLE HERMES_TEST_POOLED_STRICT \
  HERMES_TEST_QUARANTINE_MODE HERMES_TEST_QUARANTINE_MANIFEST HERMES_TEST_JUNIT_XML \
  HERMES_TEST_WORKER_SLOT \
  SSL_CERT_FILE SSL_CERT_DIR HERMES_GATEWAY_LOCK_DIR HERMES_E2E_REQUIRE_TUI CI GITHUB_ACTIONS \
  HERMES_E2E_WINDOWS_INSTALL HERMES_E2E_MACHINE_ROOT HERMES_E2E_PROFILES_ROOT HERMES_E2E_ARTIFACTS \
  HERMES_E2E_STRICT_ACCEPTANCE HERMES_E2E_UPGRADE_BASE HERMES_E2E_N1_REF \
  HERMES_E2E_INSTALL_REF HERMES_E2E_GIT_OBJECTS HERMES_E2E_KEEP_ROOT \
  HERMES_TEST_SSH_HOST HERMES_TEST_SSH_USER HERMES_TEST_SSH_PORT \
  HERMES_TEST_SSH_KEY HERMES_TEST_DOCKER_IMAGE; do
  if [ -n "${!_test_var:-}" ]; then
    TEST_ENV+=("$_test_var=${!_test_var}")
  fi
done

# ── Run in hermetic env ──────────────────────────────────────────────────────
# env -i: start with empty environment, opt-in only what we need.
# No credential var can leak — you'd have to explicitly add it here.
# Never forward HERMES_RUNTIME_DIR or UV_PYTHON_INSTALL_DIR: under a faked HOME
# they point at the account's shared stores (see _account_tool_store).
echo "▶ running per-file parallel test suite via run_tests_parallel.py"
echo "  (TZ=UTC LANG=C.UTF-8 PYTHONHASHSEED=0; clean env)"

cd "$REPO_ROOT"

# ── Pre-compile .pyc bytecode cache ─────────────────────────────────────────
# Each test file runs in its own subprocess via run_tests_parallel.py.
# Pre-building the bytecode cache once here (instead of each subprocess
# compiling on first import) avoids redundant work across ~2000 processes.
# Uses git to list tracked .py files (skips venv, node_modules, etc); which
# ones and why a pool reading stdin: scripts/run_tests/precompile.py.
# A failure only costs speed (children compile on import), so it warns.
echo "▶ pre-compiling bytecode cache"
git ls-files -z '*.py' | "$PYTHON" scripts/run_tests/precompile.py \
  || echo "⚠ pre-compiling failed (exit $?); each test process compiles on import instead" >&2

echo "▶ launching test runner"
exec env -i \
  PATH="$PATH" \
  HOME="$HOME" \
  ${WIN_ENV[@]+"${WIN_ENV[@]}"} \
  ${TEST_ENV[@]+"${TEST_ENV[@]}"} \
  TZ=UTC \
  LANG=C.UTF-8 \
  LC_ALL=C.UTF-8 \
  PYTHONHASHSEED=0 \
  PYTHONUTF8=1 \
  ${HERMES_RUN_SLOW_PET_TESTS:+HERMES_RUN_SLOW_PET_TESTS="$HERMES_RUN_SLOW_PET_TESTS"} \
  ${HERMES_E2E_BROWSER:+HERMES_E2E_BROWSER="$HERMES_E2E_BROWSER"} \
  ${HERMES_RUN_E2E:+HERMES_RUN_E2E="$HERMES_RUN_E2E"} \
  ${EXTRA_PYTHONPATH:+PYTHONPATH="$EXTRA_PYTHONPATH"} \
  ${EXTRA_PYTEST_PLUGINS:+PYTEST_PLUGINS="$EXTRA_PYTEST_PLUGINS"} \
  "$PYTHON" "$SCRIPT_DIR/run_tests_parallel.py" "$@"
