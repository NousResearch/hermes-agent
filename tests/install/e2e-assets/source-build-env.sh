#!/usr/bin/env bash
# OLD and NEW must stamp the checked-out source, not the CI driver's ref.
# A subshell preserves the workflow's identity and the git URL redirect.
source_build_env() (
  unset GITHUB_SHA GITHUB_REF GITHUB_REF_NAME GITHUB_HEAD_REF GITHUB_BASE_REF
  unset HERMES_BUILD_COMMIT HERMES_PAYLOAD_TAG HERMES_PAYLOAD_VERSION HERMES_DESKTOP_VARIANT
  "$@"
)

# One PM tool store per leg (the POSIX twin of windows-e2e.ps1's entry). setup-pm
# exports HERMES_RUNTIME_DIR (its own store) and HERMES_PYTHON for the job's
# tooling. A user's machine has one store, <HERMES_HOME>/tools, and the desktop
# smoke already runs the product that way (smoke-env.mjs drops every HERMES_*
# override). When install.sh and `hermes update` saw the job's store while the
# smoke did not, the leg finished the update twice: the smoke's source settle
# re-ran the whole completion against the second store, Chromium and cua-driver
# downloads included, inside a captured child the job log never shows (macOS
# DMG legs sat there 10-17 min on a slow network until cancelled). Drivers call
# this once, before any product step; PATH keeps setup-pm's tools for the
# driver and for older installers that expect uv on PATH.
drop_job_toolchain_env() {
  unset HERMES_RUNTIME_DIR HERMES_PYTHON VIRTUAL_ENV
}