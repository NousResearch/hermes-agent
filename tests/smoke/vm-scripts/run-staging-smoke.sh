#!/usr/bin/env bash
# run-staging-smoke.sh — staging smoke-track entry point for BOTH staging VMs
# (VM 121 / staging-nmm and VM 120 / staging-main). The bytes here are
# identical on every VM: all per-VM identity (track, unit, branch) comes from
# ~/.config/staging-smoke/track.env — see track.env.example next to this file.
# Hardcoding a track name, unit name, or VM number here is a defect: a run
# tagged with the wrong track launders a green across tracks.
#
# Zero LLM calls anywhere: Playwright render/auth/nav checks only.
# Round 2 (review round 1): the run is gated on PORT OWNERSHIP, not HTTP.
# The supervised user unit must solely own :$PORT before Playwright starts
# and must still own it after. On gate failure Playwright does NOT run
# (stale results are never trusted) and a red `port-ownership` report is
# still pushed to direwolf — a squatter serving a green page while the
# supervised unit crash-loops must make the track RED, not silently green.
set -uo pipefail
export PATH="$HOME/.local/lib/nodejs/node-current/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
# Browser system libs are extracted in userland; the staging VMs provisioned
# them under different paths — honour whichever exists (first hit wins).
for _d in "$HOME/.local/pw-libs/extract/usr/lib/x86_64-linux-gnu" \
          "$HOME/.hermes/tools/browser-libs/lib"; do
  [ -d "$_d" ] && export LD_LIBRARY_PATH="$_d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
for _f in "$HOME/.local/pw-libs/extract/etc/fonts/fonts.conf" \
          "$HOME/.hermes/tools/browser-libs/fonts.conf"; do
  [ -r "$_f" ] && export FONTCONFIG_FILE="$_f" && break
done

# Per-VM track wiring. Fail closed when missing: a runner that guesses its
# track is how cross-track green laundering happens. track.env lines all use
# ${VAR:-default} (see track.env.example), so a process-env override always
# wins over the file — that is how the forced-red proof run
# `SMOKE_UNIT=nonexistent.service run-staging-smoke.sh` still bites.
TRACK_ENV="${TRACK_ENV:-$HOME/.config/staging-smoke/track.env}"
if [ ! -r "$TRACK_ENV" ]; then
  echo "FATAL: $TRACK_ENV missing — refusing to run with unknown track identity" >&2
  exit 1
fi
# shellcheck disable=SC1090
. "$TRACK_ENV"
export DIREWOLF_TRACK="${DIREWOLF_TRACK:?DIREWOLF_TRACK must be set in track.env (main|nmm)}"
export SMOKE_BASE_URL="${SMOKE_BASE_URL:-http://127.0.0.1:${SMOKE_PORT:-9119}}"

REPO="${SMOKE_REPO:-$HOME/.hermes/hermes-agent}"
PORT="${SMOKE_PORT:-9119}"
UNIT="${SMOKE_UNIT:?SMOKE_UNIT must be set in track.env (the dashboard unit that owns the smoke port)}"
SMOKE_DIR="${SMOKE_DIR:-$HOME/staging-smoke}"
if [ -d "$REPO/tests/smoke/node_modules" ]; then SMOKE_DIR="$REPO/tests/smoke"; fi
export SMOKE_DIR

# Ownership gate: repo copy preferred (lands with fork-sync), else ~/bin.
GATE=""
for c in "$REPO/tests/smoke/port-owner-gate.sh" "$HOME/bin/port-owner-gate.sh" "$SMOKE_DIR/port-owner-gate.sh"; do
  [ -r "$c" ] && GATE="$c" && break
done
if [ -z "$GATE" ]; then
  echo "FATAL: port-owner-gate.sh not found — refusing to run an ungated smoke" >&2
  exit 1
fi
. "$GATE"

# direwolf push parameters (ingest token only; mode-600 file; never argv).
DIREWOLF_ENV="${DIREWOLF_ENV:-$HOME/.config/direwolf/push.env}"
if [ ! -r "$DIREWOLF_ENV" ]; then
  echo "FATAL: $DIREWOLF_ENV missing — a run that cannot report is worse than no run" >&2
  exit 1
fi
# shellcheck disable=SC1090
. "$DIREWOLF_ENV"
export DIREWOLF_URL DIREWOLF_INGEST_TOKEN
export SMOKE_SHA="$(git -C "$REPO" rev-parse HEAD)"

json_escape() { printf '%s' "$1" | tr '\n' ' ' | tr -d '"' | tr -d '\\'; }
GATE_JSON=""
add_gate() { # name status error
  local err entry
  err="$3"
  [ -n "$err" ] && err=",\"error\":\"$(json_escape "$err")\""
  entry="{\"name\":\"$1\",\"status\":\"$2\"${err}}"
  if [ -z "$GATE_JSON" ]; then GATE_JSON="$entry"; else GATE_JSON="$GATE_JSON,$entry"; fi
}

# ---- pre-run gate (grace: ~16s for a unit that is still (re)starting) ----
# PRE_RC is set to 0 ONLY on the success break. Never `PRE_RC=$?` after the
# if: an `if` with a false condition and no else exits 0, which once made
# every failed gate look passed and ran Playwright unsupervised (found via
# nightly direwolf id=20, fixed 2026-12-09).
PRE_MSG=""; PRE_RC=1
for _ in 1 2 3 4 5 6 7 8; do
  if PRE_MSG="$(check_owner)"; then PRE_RC=0; break; fi
  sleep 2
done

cd "$SMOKE_DIR" || exit 1
STATUS=0
if [ "$PRE_RC" -ne 0 ]; then
  echo "PRE-GATE FAIL: $PRE_MSG — Playwright skipped (suite must not bless a page we do not own)"
  add_gate "port-ownership" "failed" "$PRE_MSG"
  export SMOKE_GATE_TESTS="[$GATE_JSON]" SMOKE_IGNORE_RESULTS=1 SMOKE_SKIP_ARTIFACT=1
  node push-report.mjs || STATUS=1
  exit 1
fi
echo "$PRE_MSG"
add_gate "port-ownership" "passed" ""

npx playwright test || STATUS=$?

# ---- post-run gate: ownership must survive the whole suite ----
if POST_MSG="$(check_owner)"; then
  add_gate "port-ownership-post-smoke" "passed" ""
else
  echo "POST-GATE FAIL: $POST_MSG"
  STATUS=1
  add_gate "port-ownership-post-smoke" "failed" "$POST_MSG"
fi
export SMOKE_GATE_TESTS="[$GATE_JSON]"
node push-report.mjs || STATUS=1
exit "$STATUS"
