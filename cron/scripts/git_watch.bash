#!/usr/bin/env bash
# git-watch.bash — zero-token GitHub release watchdog for Hermes cron.
# Usage: point REPO at any Git URL (file, https, ssh). State is per-repo
# (hashed from the URL) so multiple watchdogs never collide.
#   REPO="https://github.com/NousResearch/hermes-agent.git" \
#       ~/.hermes/scripts/git-watch.bash
# Stdout discipline (Hermes watchdog pattern):
#   - first run: seeds the current newest tag, prints nothing (silent)
#   - unchanged: prints nothing (silent)
#   - new tag:   prints "NEW RELEASE (<repo>): <old> -> <new>"
#   - ls-remote failure: prints an error line and exits 0 (never spam-loop)

set -u

REPO="${REPO:-}"
if [ -z "${REPO}" ]; then
  echo "GIT WATCH ERROR: REPO env not set"
  exit 0
fi

STATE_DIR="${HERMES_HOME:-${HOME}/.hermes}"
STATE_FILE="${STATE_DIR}/git-watch.state"
mkdir -p "${STATE_DIR}"

# Per-repo state: hash the URL so two watchdogs sharing this script stay
# independent (the original gist used one shared file).
if command -v sha1sum >/dev/null 2>&1; then
  HASH=$(printf '%s' "${REPO}" | sha1sum | awk '{print $1}')
elif command -v shasum >/dev/null 2>&1; then
  HASH=$(printf '%s' "${REPO}" | shasum | awk '{print $1}')
else
  HASH=$(printf '%s' "${REPO}" | cksum | awk '{print $2}')
fi
STATE_FILE="${STATE_FILE}.${HASH}"

NOW=$(git ls-remote --tags --refs --sort=-v:refname "${REPO}" 2>/dev/null \
  | head -n 1 | awk '{sub("refs/tags/", "", $2); print $2}')

if [ -z "${NOW}" ]; then
  echo "GIT WATCH ERROR: ${REPO}"
  exit 0
fi

if [ ! -f "${STATE_FILE}" ]; then
  printf '%s' "${NOW}" > "${STATE_FILE}"
  exit 0
fi

LAST=$(cat "${STATE_FILE}" 2>/dev/null || true)

if [ "${NOW}" != "${LAST}" ]; then
  printf '%s' "${NOW}" > "${STATE_FILE}"
  echo "NEW RELEASE (${REPO}): ${LAST} -> ${NOW}"
fi
