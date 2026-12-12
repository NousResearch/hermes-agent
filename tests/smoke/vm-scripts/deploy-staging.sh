#!/usr/bin/env bash
# deploy-staging.sh — fast-forward the tracked branch onto this staging VM,
# then run the smoke track. Identical bytes on every staging VM (VM 120 /
# staging-main uses SMOKE_BRANCH=main, VM 121 / staging-nmm uses nmm — from
# ~/.config/staging-smoke/track.env, never hardcoded here).
#
# Fast-forward only: never rewrites history, refuses a dirty tree or a
# drifted checkout.
#
# Health is PORT OWNERSHIP, never HTTP (review round-1 requirement). After
# the unit restart its MainPID must be the sole listener on :$PORT before we
# declare health and run smoke, and must still own it when smoke finishes.
# curl-200 is a secondary signal only: a foreign process (competing unit or
# detached child) can serve a fully green page while the supervised unit
# crash-loops — measured live 2026-12-07. A foreign listener is killed at
# most twice; if it respawns it has a respawner (rival supervisor), which
# is reported loudly and is NOT clearable from user scope.
set -uo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"

# Per-VM track wiring. Fail closed when missing: a deploy that guesses its
# branch can fast-forward the wrong ref onto a VM.
TRACK_ENV="${TRACK_ENV:-$HOME/.config/staging-smoke/track.env}"
if [ ! -r "$TRACK_ENV" ]; then
  echo "FATAL: $TRACK_ENV missing — refusing to deploy with unknown track identity" >&2
  exit 1
fi
# shellcheck disable=SC1090
. "$TRACK_ENV"
REPO="${SMOKE_REPO:-$HOME/.hermes/hermes-agent}"
BRANCH="${SMOKE_BRANCH:?SMOKE_BRANCH must be set in track.env (main|nmm)}"
PORT="${SMOKE_PORT:-9119}"
UNIT="${SMOKE_UNIT:?SMOKE_UNIT must be set in track.env (the dashboard unit the deploy supervises)}"
HEALTH_URL="${SMOKE_HEALTH_URL:-http://127.0.0.1:${PORT}/login}"

cd "$REPO" || exit 1
cur_branch="$(git rev-parse --abbrev-ref HEAD)"
if [ "$cur_branch" != "$BRANCH" ]; then
  echo "refusing: $REPO is on '$cur_branch', expected '$BRANCH'"; exit 1
fi
if [ -n "$(git status --porcelain)" ]; then
  echo "refusing: working tree dirty — deploy only from a clean checkout"; exit 1
fi

git fetch origin "$BRANCH" || exit 1
OLD="$(git rev-parse HEAD)"
git merge --ff-only "origin/$BRANCH" || { echo "refusing: cannot fast-forward $BRANCH"; exit 1; }
NEW="$(git rev-parse HEAD)"

GATE=""
for c in "$REPO/tests/smoke/port-owner-gate.sh" "$HOME/bin/port-owner-gate.sh"; do
  [ -r "$c" ] && GATE="$c" && break
done
if [ -z "$GATE" ]; then
  echo "FATAL: port-owner-gate.sh missing — refusing an ungated deploy"; exit 1
fi
. "$GATE"

# An intentional deploy gets a fresh start-limit window (the unit may have
# tripped StartLimitBurst earlier today; that history must not wedge deploys).
systemctl --user reset-failed "$UNIT" 2>/dev/null
systemctl --user restart "$UNIT" || { echo "unit restart failed"; exit 1; }

# ---- ownership gate: MainPID is the sole listener on :$PORT ----
OK=0; KILLS=0; LAST=""
for _ in $(seq 1 45); do
  if LAST="$(check_owner)"; then OK=1; break; fi
  for p in $(all_listeners); do
    [ "$p" = "$(main_pid)" ] && continue
    KILLS=$((KILLS+1))
    if [ "$KILLS" -ge 3 ]; then
      echo "REFUSED: :$PORT keeps being re-taken by foreign pids — rival supervisor present (check system-scope 'systemctl status $UNIT'); deploy aborted, smoke skipped"
      exit 1
    fi
    echo "clearing foreign :$PORT listener pid $p"
    kill "$p" 2>/dev/null
  done
  sleep 2
done
if [ "$OK" -ne 1 ]; then
  echo "ownership gate timeout: $LAST — smoke skipped"; exit 1
fi
echo "$LAST"

# HTTP health: secondary signal only, the gate above is the certificate.
CODE=000
for _ in $(seq 1 10); do
  CODE=$(curl -s -o /dev/null -w '%{http_code}' "$HEALTH_URL" || echo 000)
  [ "$CODE" = "200" ] && break
  sleep 2
done
if [ "$CODE" != "200" ]; then
  echo "health poll failed (last HTTP $CODE) despite ownership — smoke skipped"; exit 1
fi

printf '{\n  "deployed_at": "%s",\n  "branch": "%s",\n  "sha": "%s",\n  "previous": "%s"\n}\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$BRANCH" "$NEW" "$OLD" > "$HOME/.hermes/DEPLOYED.json"
echo "deployed $BRANCH $OLD -> $NEW"

if [ "${1:-}" != "--no-smoke" ]; then
  # Resident copy first (survives ref resets), repo copy as fallback. A
  # deploy that cannot run its smoke leg must not report success: an
  # unreported track is indistinguishable from a silent-green.
  RUNNER=""
  for r in "${SMOKE_RUNNER:-}" "$HOME/bin/run-staging-smoke.sh" \
           "$REPO/tests/smoke/vm-scripts/run-staging-smoke.sh"; do
    [ -n "$r" ] && [ -r "$r" ] && RUNNER="$r" && break
  done
  if [ -z "$RUNNER" ]; then
    echo "FATAL: run-staging-smoke.sh not found — deploy healthy but track unreported; not a success" >&2
    exit 1
  fi
  "$RUNNER"
  RC=$?
  # Requirement: the gate is re-checked after the whole cycle. A green smoke
  # that ended with the port lost is NOT a green deploy.
  if POST_MSG="$(check_owner)"; then
    echo "post-smoke gate: $POST_MSG"
  else
    echo "POST-DEPLOY GATE FAIL: $POST_MSG"
    exit 1
  fi
  exit "$RC"
fi
