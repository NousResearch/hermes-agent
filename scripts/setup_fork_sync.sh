#!/usr/bin/env bash
# Local git config for syncing this fork with NousResearch/hermes-agent.
# The config lives in .git/config, not in the repo, so run this once in every clone that runs the sync
# (and in any CI job that merges upstream). Idempotent. See docs/engineering/fork-upstream-sync.md.
set -euo pipefail
git config merge.ours.driver true
git config rerere.enabled true
git config rerere.autoupdate false
printf 'merge.ours.driver=%s\nrerere.enabled=%s\n' "$(git config merge.ours.driver)" "$(git config rerere.enabled)"
