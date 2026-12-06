#!/usr/bin/env bash
# Cheap pre-check for an upstream sync: list only the files that changed on BOTH sides since the merge base.
# Only these can conflict or need a look. Files changed only upstream merge in untouched; files changed only
# in the fork stay as they are. Usage: scripts/fork_sync_touchpoints.sh [upstream-ref] (default upstream/main).
# Read-only: it runs git diff and comm, and changes nothing. See docs/engineering/fork-upstream-sync.md.
set -euo pipefail
up="${1:-upstream/main}"
git rev-parse --verify --quiet "$up^{commit}" >/dev/null || { echo "unknown ref: $up" >&2; exit 2; }
base="$(git merge-base HEAD "$up")"
fork="$(mktemp)"; ups="$(mktemp)"
trap 'rm -f "$fork" "$ups"' EXIT
# --no-renames lists a rename as delete + add, so a file renamed on one side and edited on the other still
# shows up. LC_ALL=C keeps sort and comm on the same byte order whatever the locale.
git diff --name-only --no-renames "$base" HEAD -- | LC_ALL=C sort >"$fork"
git diff --name-only --no-renames "$base" "$up" -- | LC_ALL=C sort >"$ups"
printf 'merge base %s, upstream %s\n' "$(git rev-parse --short "$base")" "$(git rev-parse --short "$up")" >&2
printf 'changed upstream: %s, changed in fork: %s, both: %s\n' "$(wc -l <"$ups")" "$(wc -l <"$fork")" "$(LC_ALL=C comm -12 "$fork" "$ups" | wc -l)" >&2
LC_ALL=C comm -12 "$fork" "$ups"
