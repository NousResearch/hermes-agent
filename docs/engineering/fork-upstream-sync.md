# Syncing the fork with upstream

Fewer conflicts on each "Reconcile: merge upstream ... into main" PR. Two tools, both local git config.

## One-time setup (every clone or CI job that runs the sync)

    scripts/setup_fork_sync.sh

This sets `merge.ours.driver=true` and `rerere.enabled=true` in `.git/config`. That file is not in the
repo, so a fresh clone has neither until the script runs.

## 1. `merge=ours` for fork-owned files

`.gitattributes` marks `/.github/CODEOWNERS merge=ours`. When both sides changed the file, the merge keeps
the fork's version and does not stop on a conflict.

- It is a keep-ours rule, not a merge. New upstream rules in that file do not arrive on their own. Read
  upstream's `git diff <base> upstream/main -- .github/CODEOWNERS` at each sync and port by hand what the
  fork wants.
- It does nothing if upstream deletes or renames the file. Git still reports modify/delete or a rename
  conflict. Resolve it by hand.
- Without the driver the attribute is ignored and the file conflicts as before.
- Only add a file here after reading its full diff against upstream. A file that differs by more than the
  owner handle (a note, a changed rule, a version number) loses upstream's side silently. Files that
  must track upstream (lockfiles, `nix/pnpm-deps-hash`, generated files) do not belong here.

## 2. rerere (reuse recorded resolution)

With `rerere.enabled`, git records how a conflict was resolved and replays it when the same conflict
comes up again, for example when a sync PR is redone after a failed attempt.

Per sync:

1. `git merge --no-commit --no-ff <upstream-sha>`
2. Git prints `Resolved '<file>' using previous resolution.` for replayed files. They are still listed as
   unmerged until staged.
3. Before `git add`, read every replayed result: `git diff` (working tree against the index) and
   `git rerere diff`. A recorded resolution can be wrong for a changed upstream.
4. Resolve the rest, run `git rerere` once after resolving so the new resolutions are recorded, then
   `git add` and commit.

`rerere.autoupdate` stays off on purpose, so replayed files are never staged without a look.
Recorded resolutions live in `.git/rr-cache` and are local. Forget a bad one with
`git rerere forget <file>`.

## 3. Cheap compare: look only at files both sides changed

Do not diff or rewrite the whole tree on each sync. Only a file changed on both sides since the merge base can
have a content conflict. Renames are listed as delete plus add, so a file renamed on one side and edited on the other
is still in the list. A new file added on both sides under the same path is too. Anything else git reports as
unmerged after the merge starts is handled by hand. Everything else either merges in untouched or stays as the fork has it.

    git fetch https://github.com/NousResearch/hermes-agent.git main:refs/remotes/upstream/main
    scripts/fork_sync_touchpoints.sh refs/remotes/upstream/main

The script is read-only. It prints the files changed on both sides (stdout) and the counts (stderr). With merge base
31cbf71 and upstream 67ebeaa6 it printed 54 files out of 1548 changed upstream and 478 changed in the fork.

Per sync:

1. Run the setup script once. Run `scripts/fork_sync_touchpoints.sh` BEFORE merging (it compares HEAD with the
   upstream ref, so after the merge starts the list is stale). Then `git merge --no-commit --no-ff <upstream-sha>`.
2. Open only the files from the list that git reports as unmerged. Skip the rest of the list unless a test fails.
3. rerere replays recorded resolutions (section 2). Read them with `git diff` before `git add`.
4. Do not reformat, rename or "tidy" files that are not in the list.

## Checking the effect

Replaying the 31cbf71 reconcile (`9321ff1b52`) with the driver on: `.github/CODEOWNERS` no longer
conflicts and equals the fork side. The other conflicts in that sync are unchanged.
