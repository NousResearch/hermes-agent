#!/usr/bin/env bash
# Cheap pre-check for an upstream sync: list only the files that changed on BOTH sides since the merge base.
# Only these can conflict or need a look. Files changed only upstream merge in untouched; files changed only
# in the fork stay as they are. Usage: scripts/fork_sync_touchpoints.sh [upstream-ref] (default upstream/main).
# Read-only: it runs git diff and comm, and changes nothing. See docs/engineering/fork-upstream-sync.md.
set -euo pipefail
up="${1:-upstream/main}"
base="$(git merge-base HEAD "$up")"
fork="$(mktemp)"; ups="$(mktemp)"
trap 'rm -f "$fork" "$ups"' EXIT
git diff --name-only "$base" HEAD | sort >"$fork"
git diff --name-only "$base" "$up" | sort >"$ups"
printf 'merge base %s, upstream %s\n' "$(git rev-parse --short "$base")" "$(git rev-parse --short "$up")" >&2
printf 'changed upstream: %s, changed in fork: %s, both: %s\n' "$(wc -l <"$ups")" "$(wc -l <"$fork")" "$(comm -12 "$fork" "$ups" | wc -l)" >&2
comm -12 "$fork" "$ups"
